"""Audit conditional zero masks and bounds on one-load weight orders."""

import argparse
import ast
from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import permutations, product
import json
from math import ceil, prod
from pathlib import Path
from zipfile import ZipFile

from ltx_banked_lowering_schedule import MODES, feed, load, packet_groups
from ltx_lowering_receiver_comparison import ARCHIVE, CAPTURE, load_array
from ltx_static_padding_bank import packed_padding, region_calendars, spatial_mask, visible


NATIVE = ARCHIVE.parent / "2026-12-02-ltx-native-convolution-captures"
NATIVE_REPORT = NATIVE / "ltx-bitchecked-native128-20261202/report.json.gz"


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def consume_peak(supports, sizes, prefix, key):
    """Minimum live bytes while processing one weight, with immediate release."""
    bit = 1 << key
    later = ~(prefix | bit)
    crossed = closed = opened = isolated = 0
    for support, size in zip(supports, sizes, strict=True):
        past, future = support & prefix, support & later
        if past and future:
            crossed += size
        elif support & bit:
            if past:
                closed += size
            elif future:
                opened += size
            else:
                isolated = max(isolated, size)
    return crossed + max(closed, opened, isolated)


def fixed_peak(supports, sizes, order):
    """Evaluate the same transition costs using only endpoint events."""
    positions = {key: position for position, key in enumerate(order)}
    begin, finish, single = Counter(), Counter(), Counter()
    for support, size in zip(supports, sizes, strict=True):
        if support:
            used = [positions[key] for key in bits(support)]
            first, last = min(used), max(used)
            if first == last:
                single[first] = max(single[first], size)
            else:
                begin[first] += size
                finish[last] += size
    largest = live = 0
    for index in range(len(order)):
        carried = live - finish[index]
        largest = max(largest, carried + max(finish[index], begin[index], single[index]))
        live = carried + begin[index]
    assert live == 0
    return largest


def union(supports):
    total = 0
    for support in supports:
        total |= support
    return total


def precedence(rows, keys):
    parents = [0] * keys
    for row in rows:
        for before, after in zip(row, row[1:]):
            assert before < after
            parents[after] |= 1 << before
    for key in range(keys):
        for before in bits(parents[key]):
            parents[key] |= parents[before]
    return tuple(parents)


def cut_lower(supports, sizes, parents, keys):
    """Any order puts one of each key pair before the other."""
    use = [0] * len(parents)
    for group, mask in enumerate(supports):
        for key in bits(mask):
            use[key] |= 1 << group
    before, after = use.copy(), use.copy()
    for key in keys:
        for parent in bits(parents[key]):
            before[key] |= use[parent]
            after[parent] |= use[key]

    @lru_cache(maxsize=None)
    def cost(mask):
        return sum(sizes[g] for g in bits(mask))

    bound = max((size for support, size in zip(supports, sizes, strict=True) if support), default=0)
    ceiling = sum(size for support, size in zip(supports, sizes, strict=True) if support)
    for i, u in enumerate(keys):
        for v in keys[i + 1:]:
            cut = cost(before[u] & after[v])
            if not parents[v] & (1 << u):
                cut = min(cut, cost(before[v] & after[u]))
            bound = max(bound, cut)
            if bound == ceiling:
                return bound
    return bound


@lru_cache(maxsize=8192)
def optimize(supports, sizes, parents):
    final = union(supports)
    keys = tuple(bits(final))
    baseline = fixed_peak(supports, sizes, keys)
    lower = cut_lower(supports, sizes, parents, keys)
    assert lower <= baseline
    if lower == baseline:
        return baseline, lower, baseline, "cut", ()

    def available(prefix):
        return [key for key in bits(final ^ prefix) if parents[key] & ~prefix == 0]

    prefix = upper = 0
    order = []
    while prefix != final:
        peak, key = min((consume_peak(supports, sizes, prefix, key), key) for key in available(prefix))
        prefix |= 1 << key
        order.append(key)
        upper = max(upper, peak)
    assert upper == fixed_peak(supports, sizes, order)
    order = tuple(order) if upper < baseline else ()
    upper = min(upper, baseline)
    if lower == upper or len(keys) > 16:
        return baseline, lower, upper, "greedy+cut" if upper == lower else "bounds", order

    @lru_cache(maxsize=None)
    def solve(prefix):
        if prefix == final:
            return 0, -1
        return min((max(consume_peak(supports, sizes, prefix, key), solve(prefix | (1 << key))[0]), key)
                   for key in available(prefix))

    best, _ = solve(0)
    prefix = 0
    order = []
    while prefix != final:
        key = solve(prefix)[1]
        prefix |= 1 << key
        order.append(key)
    assert lower <= best <= upper and fixed_peak(supports, sizes, order) == best
    return baseline, lower, best, "exact", tuple(order)


def byte_array(archive, name, dtype):
    with archive.open(name + ".npy") as stream:
        assert stream.read(8) == b"\x93NUMPY\x01\x00"
        size = int.from_bytes(stream.read(2), "little")
        header = ast.literal_eval(stream.read(size).decode("ascii"))
        assert header["descr"] == dtype and not header["fortran_order"]
        data = stream.read()
        assert len(data) == prod(header["shape"])
        return header["shape"], data


def load_masks(row, work, mode, hashes):
    relative = f"{CAPTURE}/{work['arrays']}"
    path = ARCHIVE / relative
    assert hashes[relative] == work["arrays_sha256"] == sha256(path.read_bytes()).hexdigest()
    outputs = row["outputs"]
    planes, reduction, panels = work["logical_real_products"], work["Kgroups"], work["Npanels"]
    source_rows = row["samples"] * (32 if mode == MODES[0] else 8)
    assert planes == (1 if mode == MODES[0] else 16) and panels == ceil(outputs / 128)
    assert work["logical_source_rows"] == source_rows
    with ZipFile(path) as archive:
        lhs_shape, lhs = byte_array(archive, "lhs_nonzero", "|b1")
        rhs_shape, rhs = byte_array(archive, "rhs_nonzero", "|b1")
        codes_shape, codes = byte_array(archive, "codes", "|i1")
        result_shape, result = load_array(archive, "plane_products", "<f4")
    assert lhs_shape == (planes, source_rows, reduction)
    assert rhs_shape == (planes, reduction, panels) and codes_shape == (*lhs_shape, 256)
    assert result_shape == (planes, source_rows, outputs)
    code_counts = tuple(256 - codes.count(0, 256*i, 256*(i+1)) for i in range(len(lhs)))
    assert lhs == bytes(count > 0 for count in code_counts)
    assert all(value in (0, 1) for value in rhs)
    kept = 0
    checked_zeros = 0
    for plane, source, panel in product(range(planes), range(source_rows), range(panels)):
        start = (plane * source_rows + source) * reduction
        active = sum(lhs[start + k] & rhs[(plane * reduction + k) * panels + panel]
                     for k in range(reduction))
        if not active:
            offset = (plane * source_rows + source) * outputs
            values = result[offset + panel*128:offset + min((panel+1)*128, outputs)]
            assert all(value == 0 for value in values)
            checked_zeros += len(values)
        kept += active
    assert kept == work["conditional_zero_gated_vectors"]
    assert panels * source_rows * planes * reduction == work["integer_partial_vectors"]
    return lhs, rhs, (planes, source_rows, reduction, panels), code_counts, checked_zeros


def archive_row(mode, region, regions, tile, unit):
    time, spatial_tile = divmod(tile, 4)
    if mode == MODES[1]:
        return spatial_tile * (2 * regions) + time * regions + region
    top, left = (2 * index for index in divmod(spatial_tile, 2))
    dy, dx = divmod(unit, 2)
    return region * 32 + time * 16 + (top + dy) * 4 + left + dx


def sample_origin(row, region):
    tile = row["tile"]
    grid = tuple(size // width for size, width in zip(row["output_shape"][2:], tile, strict=True))
    assert row["output_shape"][0] == 1 and prod(grid) == row["complete_regions"]
    denominator = max(1, row["samples"] - 1)
    index, remainder = divmod(region * (prod(grid) - 1), denominator)
    if 2 * remainder > denominator or (2 * remainder == denominator and index % 2):
        index += 1
    time, spatial = divmod(index, grid[1] * grid[2])
    row_index, column = divmod(spatial, grid[2])
    return tuple(i * width for i, width in zip((time, row_index, column), tile, strict=True))


def geometric_lanes(mode, native, region):
    assert native["module_padding"] == [0, 1, 1] and native["padding_mode"] == "zeros"
    assert native["kernel"] == [3, 3, 3] and native["stride"] == native["dilation"] == [1, 1, 1]
    mask = spatial_mask(sample_origin(native, region), native["input_shape"][2:], native["module_padding"])

    result = []
    for group in packet_groups(mode, native["input_shape"][1] // 16):
        for _, words in group:
            if mode == MODES[0]:
                result.append(16 * sum(visible(word, mask) for word in words))
            else:
                assert len(words) % 4 == 0
                result.append(16 * sum(any(visible(word, mask) for word in words[i:i+4])
                                       for i in range(0, len(words), 4)))
    return result, mask


def panel_data(mode, region, panel, regions, masks, timing, geometric):
    lhs, rhs, (planes, source_rows, reduction, panels), code_counts, _ = masks
    units = 4 if mode == MODES[0] else 1
    groups = [[] for _ in range(8)]
    counts = Counter()
    issued = []
    first = timing["first_prepare"] + (2 if mode == MODES[0] else 6)
    pitch = timing["prep_pitch"]
    packet = 0
    for tile in range(8):
        for unit, plane in product(range(units), range(planes)):
            source = archive_row(mode, region, regions, tile, unit)
            observed, active = {}, []
            for k in range(reduction):
                key = plane * reduction + k
                tick = first + packet * pitch
                lanes = geometric[packet]
                packet += 1
                index = (plane * source_rows + source) * reduction + k
                assert code_counts[index] <= lanes <= 256
                if not rhs[key * panels + panel]:
                    counts["rhs_skip"] += 1
                else:
                    nonzero = bool(lhs[index])
                    observed[key] = (nonzero, tick)
                    if not lanes:
                        counts["padding_skip"] += 1
                    elif nonzero:
                        active.append(key)
                        counts["issued"] += 1
                        counts["geometric_live_lanes"] += lanes
                        counts["nonzero_code_lanes"] += code_counts[index]
                    else:
                        counts["data_skip"] += 1
            groups[tile].append(observed)
            issued.append(tuple(active))
    assert packet == 8 * units * planes * reduction
    assert sum(counts[key] for key in ("padding_skip", "data_skip", "rhs_skip", "issued")) == packet
    assert len(geometric) == packet
    return groups, tuple(issued), first, first + pitch * (packet - 1), dict(counts)


def witness_checks(mode, region, regions, masks, calendars):
    lhs, rhs, (planes, source_rows, reduction, panels), _, _ = masks
    units = 4 if mode == MODES[0] else 1
    certified = []
    for case in calendars:
        witness = case["bypass"]["witness"]
        affirmatives = 0
        if witness:
            requests = []
            for index in witness:
                tile, offset = divmod(index, units * planes * reduction)
                source_unit, k = divmod(offset, reduction)
                unit, plane = divmod(source_unit, planes)
                source = archive_row(mode, region, regions, tile, unit)
                requests.append((lhs[(plane * source_rows + source) * reduction + k], plane * reduction + k))
            assert len(requests) == 16
            affirmatives = sum(all(nonzero and rhs[key * panels + panel] for nonzero, key in requests)
                               for panel in range(panels))
        certified.append(affirmatives)
    return certified


def edges(rows):
    enable, disable = {}, {}
    for row in rows:
        for key, (nonzero, tick) in row.items():
            if nonzero:
                enable[key] = min(enable.get(key, tick), tick)
            else:
                disable[key] = max(disable.get(key, tick), tick)
    return enable, {key: when for key, when in disable.items() if key not in enable}


def observe(observations, sizes, parents):
    common = set.intersection(*(set(known) for known, _ in observations))
    common_times = sorted(max(known[key] for known, _ in observations) for key in common)
    proof_time = common_times[1] if len(common_times) >= 2 else None
    supports = tuple(sum(1 << key for key in known) for known, _ in observations)
    dense = tuple(mask | sum(1 << key for key in absent)
                  for mask, (_, absent) in zip(supports, observations, strict=True))
    order = tuple(bits(union(dense)))
    initial = fixed_peak(dense, sizes, order)
    base, lower, best, proof, witness = optimize(supports, sizes, parents)
    first_exact = 0 if base == initial else None
    if first_exact is None:
        moments = sorted({tick for _, missing in observations for tick in missing.values()})
        left, right = 0, len(moments) - 1
        while left < right:
            pivot = (left + right) // 2
            remaining = tuple(act | sum(1 << key for key, when in miss.items() if when > moments[pivot])
                              for act, (_, miss) in zip(supports, observations, strict=True))
            if fixed_peak(remaining, sizes, order) <= base:
                right = pivot
            else:
                left = pivot + 1
        first_exact = moments[left]
    return dict(upper_without_flags=initial, final_fixed=base, final_upper_time=first_exact,
                universal_pair_time=proof_time, common_active_keys=len(common_times),
                possible_edges=sum(mask.bit_count() for mask in dense),
                active_edges=sum(mask.bit_count() for mask in supports),
                unique_keys=union(supports).bit_count(), dense_keys=union(dense).bit_count(),
                lower=lower, best=best, proof=proof, order=witness)


def inspect_panel(mode, panel, region, row, masks, timing, geometric):
    groups, issued, first, last, counts = panel_data(mode, region, panel, row["samples"], masks, timing, geometric)
    planes, _, reduction, _ = masks[2]
    parents = precedence(issued, planes * reduction)
    size = 2048 if mode == MODES[0] else 10240
    coarse = observe([edges(group) for group in groups], (size,) * 8, parents)
    fine = None
    if mode == MODES[0]:
        fine = observe([edges([unit]) for group in groups for unit in group], (512,) * 32, parents)
    return dict(operator=row["operator"], region=region, panel=panel, mode=mode,
                coarse=coarse, fine=fine, first_packet=first, last_packet=last,
                issued=sum(map(len, issued)), dense=len(issued) * reduction, classification=counts)


def simulate_peak(supports, sizes, order):
    """Independent literal allocation/deallocation with all within-key orders."""
    remaining = list(supports)
    live = set()
    largest = 0
    for key in order:
        bit = 1 << key
        users = tuple(index for index, value in enumerate(remaining) if value & bit)
        best = sum(sizes)
        for action in permutations(users):
            copies = live.copy()
            high = sum(sizes[i] for i in copies)
            for i in action:
                copies.add(i)
                high = max(high, sum(sizes[j] for j in copies))
                if remaining[i] == bit:
                    copies.remove(i)
            best = min(best, high)
        largest = max(largest, best)
        for i in users:
            remaining[i] ^= bit
            if remaining[i]:
                live.add(i)
            else:
                live.discard(i)
    assert not live and not any(remaining)
    return largest


def controls():
    checked = 0
    for supports in product(range(1, 8), repeat=3):
        keys = tuple(bits(union(supports)))
        sizes = (1, 2, 3)
        for required in ((), ((0, 1),), ((0, 2),), ((1, 2),), ((0, 1, 2),)):
            parents = precedence([tuple(k for k in row if k in keys) for row in required], 3)
            peaks = []
            for order in permutations(keys):
                index = {key: i for i, key in enumerate(order)}
                if all(index[before] < index[key] for key in keys for before in bits(parents[key])):
                    peak = fixed_peak(supports, sizes, order)
                    assert peak == simulate_peak(supports, sizes, order)
                    peaks.append(peak)
                    checked += 1
            base, lower, best, proof, witness = optimize(supports, sizes, parents)
            assert lower <= min(peaks) == best <= base and proof != "bounds"
            if witness:
                assert fixed_peak(supports, sizes, witness) == best
    return checked


def padding_controls():
    checked = 0
    for height, width, channels, block in product(range(1, 5), range(1, 5), (1, 3, 5), (2, 4, 8)):
        measured = packed_padding(height, width, channels, block)
        issues = terms = 0
        for y, x in product(range(height), range(width)):
            flags = [0 <= y + i - 1 < height and 0 <= x + j - 1 < width
                     for _, i, j, _ in product(range(3), range(3), range(3), range(channels))]
            issues += sum(any(flags[offset:offset+block]) for offset in range(0, len(flags), block))
            terms += sum(flags)
        assert issues == measured["active_issues"] and terms == measured["active_lanes"]
        checked += 1
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checked = controls()
    padding_checked = padding_controls()
    ledger, _, parent = load()
    native_bytes = gzip.decompress(NATIVE_REPORT.read_bytes())
    native_hash = sha256(native_bytes).hexdigest()
    assert native_hash == ledger["capture_report_sha256"]
    native = json.loads(native_bytes)
    assert native["checkpoint"] == ledger["checkpoint"] and native["capture_matches_native_bytes"]
    manifest = json.loads((ARCHIVE / "evidence.json").read_bytes())
    hashes = {item["archive"]: item["sha256"] for item in manifest["files"]}
    panels = []
    banks = []
    layers = []
    zero_values = 0
    for row in ledger["operators"]:
        native_row = native["calls"][row["operator"]]
        assert row["layer"] == native_row["layer"] and row["samples"] == native_row["samples"]
        assert row["native_arrays_sha256"] == native_row["arrays_sha256"]
        h, w = native_row["output_shape"][-2:]
        layers.append(dict(operator=row["operator"], shape=[h, w], channels=row["channels"],
                           padding=packed_padding(h, w, row["channels"], 256)))
        for mode in MODES:
            work = next(s for s in row["schemes"] if s["scheme"] == mode)
            masks = load_masks(row, work, mode, hashes)
            zero_values += masks[-1]
            _, timing = feed(mode, row["channels"], "aligned", False, 1, 1 if mode == MODES[0] else 4)
            assert "first_prepare" in timing
            geometry = [geometric_lanes(mode, native_row, region) for region in range(row["samples"])]
            partition = []
            for region, (lanes, mask) in enumerate(geometry):
                bank = region_calendars(mode, row["channels"], mask)
                assert all(case["bypass"]["active_packets"] == sum(value > 0 for value in lanes) for case in bank)
                affirmatives = witness_checks(mode, region, row["samples"], masks, bank)
                banks.append(dict(operator=row["operator"], region=region, mode=mode, calendars=bank,
                                  affirmative_panels=affirmatives, panels=work["Npanels"]))
                partition.extend(inspect_panel(mode, panel, region, row, masks, timing, lanes)
                                 for panel in range(work["Npanels"]))
            assert sum(case["issued"] for case in partition) == work["conditional_zero_gated_vectors"]
            assert sum(case["dense"] for case in partition) == work["integer_partial_vectors"]
            panels.extend(partition)
    assert len(panels) == 2 * len({(p["operator"], p["region"], p["panel"]) for p in panels})
    args.output.mkdir(parents=True, exist_ok=False)
    scaling = [dict(shape=[size, size], channels=channels, block=block,
                    **packed_padding(size, size, channels, block))
               for size, channels, block in product((4, 8, 16, 32, 64, 128), (128, 256, 1024), (128, 256))]
    result = dict(controls=checked, padding_controls=padding_checked, parent=parent,
                  native_source=native_hash, operators=len(ledger["operators"]), zero_result_values=zero_values,
                  panels=panels, banks=banks, layers=layers, padding_scaling=scaling)
    (args.output / "report.json.gz").write_bytes(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
    print(f"Verified {checked} small legal orders and {len(panels)} learned panel/lowering pairs", flush=True)


if __name__ == "__main__":
    main()
