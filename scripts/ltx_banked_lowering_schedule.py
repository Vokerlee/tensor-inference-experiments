"""Join learned LTX convolution errors with bounded bank and retirement schedules."""

import argparse
from bisect import bisect_left
from collections import Counter, OrderedDict, defaultdict, deque
from functools import lru_cache
import gzip
from hashlib import sha256
from heapq import heappop, heappush
from itertools import permutations, product
import json
from math import ceil
from pathlib import Path
from zipfile import ZipFile

from conv_bank_deadlines import SUPPORT, bank_of, bounds, latest
from ltx_norm2_lowering_comparison import norm_regions


ROOT = Path(__file__).resolve().parents[1]
LEDGER = "reports/statistics/2026-12-02-ltx-encoded-convolution-controls"
COMPACT = "ltx-encoded-controls-compact-20261202/report.json.gz"
RECEIVER = "reports/statistics/2026-12-17-ltx-lowering-receiver-comparison/evidence.zip"
MODES = ("direct-im2col", "spatial-f2")
PATCH = (4, 6, 6)
BANKS = 8
DEPTH = 512
WORD_VALUES = 16
WORD_BYTES = 2 * WORD_VALUES
K_WORDS = 256 // WORD_VALUES
LHS_BYTES = 256 + 4
RHS_BYTES = 128 * (256 + 4)
OPERAND_BYTES = 2**21
RESULT_BYTES = 2**21


def groups(mode, chunks):
    """Use archive K order within a tile, and a common spatial tile order."""
    for t, y, x in product(range(2), (0, 2), (0, 2)):
        packets = []
        if mode == MODES[0]:
            for a, b in product(range(2), repeat=2):
                words = [((t + z) * 6 + y + a + i, x + b + j, k)
                         for z, i, j, k in product(range(3), range(3), range(3), range(chunks))]
                packets.extend(((0, offset // K_WORDS), tuple(words[offset:offset + K_WORDS]))
                               for offset in range(0, len(words), K_WORDS))
        else:
            terms = list(product(range(3), range(chunks)))
            for plane, (ys, xs) in enumerate(product(SUPPORT, repeat=2)):
                for offset in range(0, len(terms), K_WORDS):
                    words = tuple(((t + z) * 6 + y + i, x + j, k)
                                  for z, k in terms[offset:offset + K_WORDS]
                                  for i, j in product(ys, xs))
                    packets.append(((plane, offset // K_WORDS), words))
        yield packets


@lru_cache(maxsize=None)
def packet_groups(mode, chunks):
    return tuple(groups(mode, chunks))


def source(chunks, layout, write_gap):
    writes = [[] for _ in range(BANKS)]
    cycle = 0
    for row, col in product(range(PATCH[0] * PATCH[1]), range(PATCH[2])):
        slots = [cycle] * BANKS
        for chunk in range(chunks):
            word = (row, col, chunk)
            bank = bank_of(word, BANKS, layout)
            writes[bank].append((slots[bank], word))
            slots[bank] += write_gap
        cycle = max(slots)
    birth, overwrite = {}, {}
    for queue in writes:
        for index, (slot, word) in enumerate(queue):
            birth[word] = slot + 1
            overwrite[word] = queue[index + DEPTH][0] if index + DEPTH < len(queue) else None
    return birth, overwrite, [set(slot for slot, _ in queue) for queue in writes]


def windows(birth, overwrite, first, start, layout):
    jobs = [[] for _ in range(BANKS)]
    for word, release in birth.items():
        deadline = start + first[word]
        if overwrite[word] is not None:
            deadline = min(deadline, overwrite[word])
        jobs[bank_of(word, BANKS, layout)].append((deadline, release, word))
    return jobs


def overload(jobs, busy):
    """An independent forward EDF check and a verifiable interval witness."""
    for bank, (job_set, writes) in enumerate(zip(jobs, busy, strict=True)):
        ordered = sorted((release, deadline, word) for deadline, release, word in job_set)
        for release, deadline, word in ordered:
            if release >= deadline:
                return dict(bank=bank, empty=[release, deadline - 1], word=word)
        pending = []
        served = []
        index = 0
        for cycle in range(max(deadline for _, deadline, _ in ordered) + 1):
            while index < len(ordered) and ordered[index][0] <= cycle:
                release, deadline, word = ordered[index]
                heappush(pending, (deadline, release, word))
                index += 1
            if pending and pending[0][0] <= cycle:
                deadline = pending[0][0]
                first = 1 + next((slot for slot, stop in reversed(served) if stop > deadline), -1)
                unavailable = sorted(writes)
                demand = sum(r >= first and d <= deadline for r, d, _ in ordered)
                occupied = bisect_left(unavailable, deadline) - bisect_left(unavailable, first)
                capacity = deadline - first - occupied
                assert demand > capacity
                return dict(bank=bank, interval=[first, deadline - 1], demand=demand, capacity=capacity)
            if cycle not in writes:
                deadline = heappop(pending)[0] if pending else float("inf")
                served.append((cycle, deadline))
        assert index == len(ordered) and not pending
    return None


def peak(intervals):
    events = Counter()
    for begin, end, size in intervals:
        assert begin <= end
        events[begin] += size
        events[end] -= size
    live = high = 0
    for time in sorted(events):
        live += events[time]
        high = max(high, live)
    assert live == 0
    return high


@lru_cache(maxsize=None)
def feed(mode, channels, layout, shared, write_gap, pitch):
    chunks = channels // WORD_VALUES
    assert channels == chunks * WORD_VALUES
    group_plan = packet_groups(mode, chunks)
    flat = [words for group in group_plan for _, words in group]
    first, last = bounds(flat, pitch)
    birth, overwrite, writes = source(chunks, layout, write_gap)
    assert first.keys() == birth.keys()
    occupied = writes if shared else [set() for _ in writes]
    high = max(birth.values()) + max(map(len, writes))

    def solve(start):
        jobs = windows(birth, overwrite, first, start, layout)
        return latest(jobs, occupied, 0, shared)

    if solve(high) is None:
        failure = overload(windows(birth, overwrite, first, high, layout), occupied)
        assert failure is not None
        return None, dict(bank_failure=failure, tested_start=high)
    low = 0
    while low < high:
        mid = (low + high) // 2
        if solve(mid) is None:
            low = mid + 1
        else:
            high = mid
    reads = solve(low)
    assert reads.keys() == birth.keys()
    assert overload(windows(birth, overwrite, first, low, layout), occupied) is None
    for word, slot in reads.items():
        before_overwrite = overwrite[word] is None or slot < overwrite[word]
        assert birth[word] <= slot < low + first[word] and before_overwrite
    previous = overload(windows(birth, overwrite, first, low - 1, layout), occupied)
    assert previous is not None
    cache = peak((slot + 1, low + last[word], WORD_BYTES) for word, slot in reads.items())
    return group_plan, dict(first_prepare=low, prep_pitch=pitch, one_tick_earlier=previous,
                            raw_read_bytes=len(reads) * WORD_BYTES, raw_copy_peak=cache)


@lru_cache(maxsize=64)
def matrix_requests(key, channels, panels, order, plane_order=()):
    """Optionally expose completed Winograd planes in a declared issue order."""
    mode, layout, ports, gap, price = key
    if plane_order:
        assert mode == MODES[1] and sorted(plane_order) == list(range(16))
    group_plan, feeder = feed(mode, channels, layout, ports == "shared", gap, price)
    entries = len(group_plan[0])
    assert all(len(group) == entries for group in group_plan)
    reserve = len(group_plan) * entries * LHS_BYTES
    rhs_slots = (OPERAND_BYTES - reserve) // RHS_BYTES
    assert rhs_slots > 0
    block_cache = OrderedDict()
    misses = 0
    tiles = range(len(group_plan))
    weights = defaultdict(list)
    for index, (weight, _) in enumerate(group_plan[0]):
        weights[weight].append(index)
    if plane_order:
        ranks = {plane: rank for rank, plane in enumerate(plane_order)}
        ordered_weights = sorted(weights, key=lambda weight: (ranks[weight[0]], weight[1]))
        indices = tuple(index for weight in ordered_weights for index in weights[weight])
        plane_end = {group_plan[0][index][0][0]: index for index in indices}
    else:
        ordered_weights = weights
        indices = tuple(range(entries))
    if order.startswith("weight-major/"):
        batch = int(order.split("/")[1])
        assert len(tiles) % batch == 0
        schedule = ((panel, tuple(range(start, start + batch)), True)
                    for panel, start in product(range(panels), range(0, len(tiles), batch)))
    elif order == "panel-major":
        schedule = ((panel, (tile,), False) for panel, tile in product(range(panels), tiles))
    else:
        assert order == "tile-major"
        schedule = ((panel, (tile,), False) for tile, panel in product(tiles, range(panels)))
    batches = []
    for panel, tile_batch, stationary in schedule:
        requests = []
        refs = (((tile, index) for weight in ordered_weights for tile in tile_batch for index in weights[weight])
                if stationary else product(tile_batch, indices))
        for tile, index in refs:
            weight = group_plan[tile][index][0]
            prepared = feeder["first_prepare"] + (tile * entries + index) * feeder["prep_pitch"]
            prepared += 2 if mode == MODES[0] else 6
            cache_key = (panel, weight)
            miss = cache_key not in block_cache
            if miss:
                if len(block_cache) == rhs_slots:
                    block_cache.popitem(last=False)
                block_cache[cache_key] = None
                misses += 1
            block_cache.move_to_end(cache_key)
            mark = tile if index == entries - 1 else None
            if plane_order:
                plane = weight[0]
                mark = (tile, ranks[plane]) if index == plane_end[plane] else None
            requests.append((prepared, miss, mark))
        if plane_order:
            assert tuple(tile for _, _, mark in requests if mark is not None
                         for tile, position in (mark,) if position == 15) == tile_batch
        else:
            assert tuple(tile for _, _, tile in requests if tile is not None) == tile_batch
        assert requests[-1][2] is not None
        batches.append((len(tile_batch), tuple(requests)))
    if order == "weight-major/8":
        assert misses == panels * len(weights)
    return batches, misses, reserve, rhs_slots, entries * len(group_plan)


@lru_cache(maxsize=None)
def matrix_trace(key, channels, panels, order, matrix_ticks, tick_scale=1, rhs_ticks=None):
    batches, misses, reserve, slots, packets = matrix_requests(key, channels, panels, order)
    if rhs_ticks is None:
        rhs_ticks = tick_scale * ceil(RHS_BYTES / 4096)
    trace = []
    for _, requests in batches:
        earliest = duration = 0
        milestones = []
        for prepared, miss, tile in requests:
            ticks = matrix_ticks + rhs_ticks * miss
            earliest = max(earliest, tick_scale * prepared) + ticks
            duration += ticks
            if tile is not None:
                milestones.append((tile, earliest, duration))
        assert milestones[-1][1:] == (earliest, duration)
        trace.append(milestones)
    return trace, misses, reserve, slots, packets


class OrderedOperandDelivery:
    """Reserve credit at transfer start and release it at consumer acceptance.

    The caller provides releases in the fixed transfer/consumption order.
    Its ready time includes previous consumer work and any external dependency.
    Transfers are nonpreemptive. The credit count includes the in-flight packet.
    """

    def __init__(self, ticks, slots):
        if ticks < 0 or slots <= 0:
            raise ValueError("Nonnegative transfer time and positive credit are required.")
        self.ticks = ticks
        self.freedom = deque([0] * slots)
        self.finish = 0

    def accept(self, release, consumer_ready):
        self.finish = max(release, self.finish, self.freedom.popleft()) + self.ticks
        accepted = max(consumer_ready, self.finish)
        self.freedom.append(accepted)
        return accepted


def matrix_batch(delivery, requests, tick, matrix_ticks, rhs_ticks, tick_scale):
    """Place the ordered LHS transfers independently of matrix/weight service."""
    for prepared, miss, tile in requests:
        accepted = delivery.accept(tick_scale * prepared, tick)
        tick = accepted + matrix_ticks + rhs_ticks * miss
        if tile is not None:
            yield tile, tick


@lru_cache(maxsize=None)
def service(key, channels, panels, order, matrix_ticks, return_ticks, placement, result_cap, tick_scale=1,
            rhs_ticks=None, lhs_ticks=None, lhs_slots=1):
    """Use integer time units, with one base tick equal to tick_scale units.

    Matrix issue duration and optional RHS load duration use units.
    The number and identity of loads are independent of load duration.
    Feeder, inverse and return service use base ticks. The optional LHS
    transfer uses time units and a dedicated credit pool outside the
    operand store. Its consumer latch is released from FIFO credit when
    the serialized weight/array service accepts the operand.
    """
    mode = key[0]
    if lhs_ticks is None:
        trace, misses, reserve, rhs_slots, packets = matrix_trace(
            key, channels, panels, order, matrix_ticks, tick_scale, rhs_ticks
        )
        batches = [(len(group), group) for group in trace]
        delivery = None
    else:
        batches, misses, reserve, rhs_slots, packets = matrix_requests(key, channels, panels, order)
        delivery = OrderedOperandDelivery(lhs_ticks, lhs_slots)
        if rhs_ticks is None:
            rhs_ticks = tick_scale * ceil(RHS_BYTES / 4096)
    return_ticks *= tick_scale
    tick = returns = adds = 0
    link = inverse = 0
    launches, complete = [], []
    spatial_group_ready = [0] * 8
    packets_per_result = 4 if mode == MODES[0] else 16
    # Reserve both plane sums and the inverse destination for each live group.
    record = (packets_per_result + (4 if mode == MODES[1] else 0)) * 512
    credits = result_cap // record if result_cap else 1
    assert credits >= 1
    for count, group in batches:
        next_group = len(complete) + count - credits
        assert count <= credits
        if next_group > 0:
            tick = max(tick, complete[next_group - 1])
        launches.extend([tick] * count)
        start = tick
        if delivery is None:
            completions = ((tile, max(start + duration, earliest)) for tile, earliest, duration in group)
        else:
            completions = matrix_batch(delivery, group, start, matrix_ticks, rhs_ticks, tick_scale)
        for tile, tick in completions:
            # Local K reductions produce one vector per spatial position or plane.
            inverse_adds = 0 if mode == MODES[0] else 24
            emitted = 4 if placement == "local" else packets_per_result
            returns += emitted
            inverse_ticks = tick_scale * ceil(inverse_adds / 4)
            if placement == "local":
                inverse = max(tick, inverse) + inverse_ticks
                link = max(inverse, link) + return_ticks * emitted
                finish = link
            else:
                link = max(tick, link) + return_ticks * emitted
                inverse = max(link, inverse) + inverse_ticks
                finish = inverse
            adds += inverse_adds
            complete.append(finish)
            spatial_group_ready[tile] = finish
    result_peak = peak((begin, end, record) for begin, end in zip(launches, complete, strict=True))
    assert result_peak <= record * credits
    return dict(first_spatial_group=complete[0], last_spatial_group=complete[-1], rhs_loads=misses,
                rhs_bytes=misses * RHS_BYTES, array_lhs_bytes=panels * packets * 256,
                fp32_return_bytes=returns * 512, inverse_vector_adds=adds, operand_reserved=reserve,
                rhs_slots=rhs_slots, completed_spatial_vectors=32 * panels,
                result_peak=result_peak, result_record=record,
                spatial_group_ready=spatial_group_ready)


def controls():
    # Greedy reverse matching and forward interval witnesses must agree even
    # under write masks. These small cases cover feasible and impossible jobs.
    checked = 0
    for releases in product(range(3), repeat=3):
        for stops in product(range(1, 4), repeat=3):
            jobs = [[(stop, release, i) for i, (stop, release) in enumerate(zip(stops, releases))]]
            for write_mask in ({0}, {1}, {2}, set()):
                failure = overload(jobs, [write_mask])
                free = sorted(set(range(3)) - write_mask)
                feasible = any(all(r <= slot < d for slot, r, d in zip(slots, releases, stops, strict=True))
                               for slots in permutations(free, len(releases)))
                assert (failure is None) == feasible == (latest(jobs, [write_mask], 0, True) is not None)
                checked += 1
    return checked


def load_ledger():
    manifest = json.loads((ROOT / LEDGER / "index.json").read_bytes())
    ledger_path = ROOT / LEDGER / COMPACT
    ledger_bytes = ledger_path.read_bytes()
    assert any(item["archive"] == COMPACT and item["archive_sha256"] == sha256(ledger_bytes).hexdigest()
               for item in manifest["files"])
    return json.loads(gzip.decompress(ledger_bytes))


def load():
    ledger = load_ledger()
    parent = ROOT / RECEIVER
    quality_hash = sha256(parent.read_bytes()).hexdigest()
    quality_manifest = json.loads(parent.with_name("index.json").read_bytes())
    assert any(item["archive"] == parent.name and item["sha256"] == quality_hash
               for item in quality_manifest["files"])
    with ZipFile(parent) as archive:
        receiver = json.loads(gzip.decompress(archive.read("records.json.gz")))
    assert set(receiver["schemes"]) == set(MODES)
    return ledger, receiver["records"], quality_hash


def best_times(item, matrix, link, placement, cap):
    series = item["credit_series"] if cap else item["series"]
    times = []
    for order in ("panel-major", "tile-major"):
        label = f"{order}/{matrix}/{link}/{placement}"
        if label in series:
            row = series[label][str(cap)] if cap else series[label]
            times.append(row["last_spatial_group"])
    return min(times, default=None)


def compare(counts, quality, ticks, cut, tolerance):
    for region in quality:
        reference = region["reference_energy"][cut]
        admissible = [mode for mode, time in zip(MODES, ticks, strict=True) if time is not None
                      and region["modes"][mode]["sse"][cut] * tolerance**2 <= reference]
        counts["/".join(admissible) or "none"] += 1
        if len(admissible) == 2:
            winner = "tie" if ticks[0] == ticks[1] else MODES[int(ticks[1] < ticks[0])]
            counts["fastest/" + winner] += 1


def norm_completion(row, panels, tick_scale=1):
    engine = 0
    for release in row["spatial_group_ready"]:
        # Sum squares, accumulate across panels, rescale four pixels,
        # and take four reciprocal square roots.
        engine = max(engine, release) + tick_scale * (12 * panels + 4)
    return engine


def norm_schedule(key, channels, panels, matrix, link, placement, reuse=False):
    # Reserve the complete spatial region for the all-channel RMS input,
    # from the same result store as the in-flight contraction records.
    staging = 32 * panels * 512
    times = []
    orders = ("panel-major", "tile-major")
    if reuse:
        orders += tuple(f"weight-major/{count}" for count in (1, 2, 4, 8))
    for order in orders:
        row = service(key, channels, panels, order, matrix, link, placement, RESULT_BYTES - staging)
        times.append(norm_completion(row, panels))
    return min(times)


def generate(ledger, quality, native):
    compared = defaultdict(Counter)
    normalized = defaultdict(Counter)
    reuse_comparison = defaultdict(Counter)
    outcomes = []
    operator_results = {}
    per_region = defaultdict(list)
    for row in quality:
        per_region[row["operator"]].append(row)
    for row in ledger:
        operator, channels, outputs = (row[key] for key in ("operator", "channels", "outputs"))
        panels = ceil(outputs / 128)
        assert len(per_region[operator]) == row["samples"]
        for mode, layout, ports, gap, price in product(MODES, ("aligned", "rotated"),
                                                       ("shared", "split"), (1, 2), (1, 4)):
            if mode == MODES[0] and price != 1:
                continue
            plan, metrics = feed(mode, channels, layout, ports == "shared", gap, price)
            key = (mode, layout, ports, gap, price)
            item = dict(operator=operator, mode=mode, layout=layout, ports=ports,
                        write_gap=gap, prep_pitch=price, feed=metrics, series={}, credit_series={}, reuse_series={})
            operator_results[operator, key] = item
            outcomes.append(item)
            if plan is None:
                continue
            work = next(entry for entry in row["schemes"] if entry["scheme"] == mode)
            assert panels * sum(map(len, plan)) * row["samples"] == work["integer_partial_vectors"]
            for order, matrix, link, placement in product(("panel-major", "tile-major"), (1, 4), (1, 4),
                                                           ("local", "external")):
                label = f"{order}/{matrix}/{link}/{placement}"
                serial = service(key, channels, panels, order, matrix, link, placement, 0)
                item["series"][label] = serial
                profiles = {str(cap): service(key, channels, panels, order, matrix, link, placement, cap)
                            for cap in (2**14, 2**16, RESULT_BYTES)}
                times = [serial["last_spatial_group"], *(p["last_spatial_group"] for p in profiles.values())]
                assert times == sorted(times, reverse=True)
                assert all(case["rhs_loads"] == serial["rhs_loads"] and case["first_spatial_group"] == serial["first_spatial_group"]
                           for case in profiles.values())
                item["credit_series"][label] = profiles
            if (layout, ports, gap) == ("aligned", "split", 1):
                record = serial["result_record"]
                for matrix, link, placement, cap in product((1, 4), (1, 4), ("local", "external"),
                                                            (2**14, 2**16, RESULT_BYTES)):
                    label = f"{matrix}/{link}/{placement}/{cap}"
                    choices = {str(size): service(key, channels, panels, f"weight-major/{size}",
                                                   matrix, link, placement, cap)
                               for size in (1, 2, 4, 8) if record * size <= cap}
                    loads = [case["rhs_loads"] for case in choices.values()]
                    assert loads == sorted(loads, reverse=True)
                    item["reuse_series"][label] = choices
        for layout, ports, gap, price in product(("aligned", "rotated"), ("shared", "split"), (1, 2), (1, 4)):
            direct_key = (MODES[0], layout, ports, gap, 1)
            winograd_key = (MODES[1], layout, ports, gap, price)
            direct = operator_results[operator, direct_key]
            winograd = operator_results[operator, winograd_key]
            for matrix, link, placement, cap in product((1, 4), (1, 4), ("local", "external"),
                                                        (0, 2**14, 2**16, RESULT_BYTES)):
                ticks = [best_times(item, matrix, link, placement, cap) for item in (direct, winograd)]
                for cut, tolerance in product(("local", "relu", "x_contrast", "relu_x_contrast"), (32, 64, 128)):
                    key = f"{layout}/{ports}/{gap}/{price}/{matrix}/{link}/{placement}/{cut}/{tolerance}"
                    if cap:
                        key = f"credit-{cap}/{key}"
                    compare(compared[key], per_region[operator], ticks, cut, tolerance)
                if cap and direct["reuse_series"] and winograd["reuse_series"]:
                    label = f"{matrix}/{link}/{placement}/{cap}"
                    extended = [min(before, *(p["last_spatial_group"] for p in item["reuse_series"][label].values()))
                                for before, item in zip(ticks, (direct, winograd), strict=True)]
                    for cut, tolerance in product(("local", "x_contrast"), (64, 128)):
                        compare(reuse_comparison[f"{price}/{label}/{cut}/{tolerance}"],
                                per_region[operator], extended, cut, tolerance)
            native_quality = native.get(operator, ())
            if native_quality:
                for matrix, link, placement in product((1, 4), (1, 4), ("local", "external")):
                    ticks = [norm_schedule(key, channels, panels, matrix, link, placement) if item["series"] else None
                             for key, item in ((direct_key, direct), (winograd_key, winograd))]
                    for tolerance in (32, 64, 128):
                        name = f"{layout}/{ports}/{gap}/{price}/{matrix}/{link}/{placement}/{tolerance}"
                        compare(normalized[name], native_quality, ticks, "norm2", tolerance)
                    if direct["reuse_series"] and winograd["reuse_series"]:
                        extended = [norm_schedule(key, channels, panels, matrix, link, placement, reuse=True)
                                    for key in (direct_key, winograd_key)]
                        assert all(after <= before for before, after in zip(ticks, extended, strict=True))
                        for tolerance in (32, 64, 128):
                            key = f"{price}/{matrix}/{link}/{placement}/{RESULT_BYTES}/norm2/{tolerance}"
                            compare(reuse_comparison[key], native_quality, extended, "norm2", tolerance)
    return outcomes, dict(compared), dict(normalized), dict(reuse_comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checked = controls()
    ledger, quality, parent = load()
    native, source = norm_regions(ledger)
    native_by_operator = defaultdict(list)
    for (operator, region), values in native.items():
        native_by_operator[operator].append(dict(
            region=region, reference_energy={"norm2": values[MODES[0]]["reference_energy"]},
            modes={mode: {"sse": {"norm2": entry["sse"]}} for mode, entry in values.items()},
        ))
    schedules, decisions, normalized, reuse = generate(ledger["operators"], quality, native_by_operator)
    assert len(quality) == 232 and len(ledger["operators"]) == 45
    assert all(sum(count for key, count in row.items() if not key.startswith("fastest/")) == 232
               for row in decisions.values())
    assert all(sum(count for key, count in row.items() if not key.startswith("fastest/")) == len(native)
               for row in normalized.values())
    assert all(sum(count for case, count in row.items() if not case.startswith("fastest/"))
               == (len(native) if "/norm2/" in key else len(quality)) for key, row in reuse.items())
    norm_quality = [dict(operator=operator, region=region, modes=entry)
                    for (operator, region), entry in native.items()]
    report = dict(quality_parent_sha256=parent, controls=checked, operators=45,
                  regions=len(quality), schedules=schedules, comparisons=decisions,
                  norm_quality=norm_quality, norm_source=source, norm_comparisons=normalized,
                  reuse_comparisons=reuse)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))
    print(f"Verified {checked} small bank calendars, {len(schedules)} hardware profiles and {len(decisions)} comparisons", flush=True)


if __name__ == "__main__":
    main()
