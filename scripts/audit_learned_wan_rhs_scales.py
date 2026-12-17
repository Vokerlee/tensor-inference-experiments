"""Check joint source/weight scale coding on learned Wan N128 weight panels."""

import argparse
import ast
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from math import fsum, isclose, ldexp, prod, sqrt
from pathlib import Path
from struct import unpack
from zipfile import ZipFile

from audit_convolution_packet_exactness import linear, nearest_even, source_codes
from audit_convolution_shared_rhs import chunks, common_template, exact_interval, is_legal, row_exponent, scaled_integer
from conv_lattice_promotion import UNIT, raw_integer
from lowbit_convolution_vector_contract import AT, BT


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/learned-wan-receiver-admission-20261217/protocol.json"
CHANNELS = 256
PANEL = 128
TAPS = 9
FORM = ((2, 0, 0), (1, 1, 1), (1, -1, 1), (0, 0, 2))


def load(spec, path):
    data = (ROOT / path).read_bytes()
    assert sha256(data).hexdigest() == spec["files"][path]
    return data


def member(blob, name, dtype):
    with ZipFile(BytesIO(blob)) as archive, archive.open(name + ".npy") as stream:
        assert stream.read(8) == b"\x93NUMPY\x01\x00"
        count = int.from_bytes(stream.read(2), "little")
        header = ast.literal_eval(stream.read(count).decode("ascii"))
        assert header["descr"] == dtype and not header["fortran_order"]
        return header["shape"], stream.read()


def load_weights(blob):
    size, buffer = member(blob, "codes", "|i1")
    exponent_shape, exponent_buffer = member(blob, "exponents", "<i4")
    assert size == (3, TAPS * CHANNELS, CHANNELS) and exponent_shape == (TAPS, CHANNELS)
    raw = memoryview(buffer).cast("b")
    exponents = chunks(unpack(f"<{TAPS * CHANNELS}i", exponent_buffer), CHANNELS)
    kernels = []
    for tap in range(TAPS):
        frames = []
        for dt in range(3):
            start = (dt * TAPS + tap) * CHANNELS**2
            frames.append(tuple(tuple(raw[start + k * CHANNELS + out] for k in range(CHANNELS))
                                for out in range(CHANNELS)))
        assert max(abs(value) for frame in frames for lane in frame for value in lane) <= 127
        kernels.append(tuple(frames))
    return kernels, exponents


def source_tiles(blob):
    shape, buffer = member(blob, "source", "<f4")
    assert shape == (2, 4, 8, TAPS * CHANNELS)
    assert len(buffer) == prod(shape) * 4
    all_words = unpack(f"<{prod(shape)}I", buffer)
    for pair, location in product(range(2), (1, 4)):
        frames = []
        for frame in range(4):
            start = (((pair * 4 + frame) * 8 + location) * CHANNELS * TAPS)
            source = all_words[start:start + CHANNELS * TAPS]
            assert all((word & 65535) == 0 for word in source)
            frames.append(tuple(raw_integer(word >> 16) for word in source))
        yield tuple(tuple(frame[k * TAPS + tap] for frame in frames for tap in range(TAPS))
                    for k in range(CHANNELS))


def prepared_sources(channels):
    direct = [[tuple(row[frame * TAPS + tap] for row in channels) for frame in range(4)]
              for tap in range(TAPS)]
    transformed = [[tuple(sum(value * basis for value, basis in zip(stencil, bt, strict=True))
                          for stencil in zip(*tap, strict=True)) for bt in BT] for tap in direct]
    return direct, transformed


def encoded_source(raw, size):
    cooked = []
    for block in chunks(raw, size):
        codes, step = source_codes(block)
        cooked.extend(tuple(value * step for value in channel) for channel in codes)
    return cooked


def prepared_weights(kernels):
    temporal = []
    rounded = []
    shifts = []
    for taps in kernels:
        plane_values, rounded_values, headers = [], [], []
        for coefficients in FORM:
            block = []
            qblock = []
            qheaders = []
            for frames in zip(*taps, strict=True):
                row = tuple(sum(value * coefficient for value, coefficient in zip(values, coefficients, strict=True))
                            for values in zip(*frames, strict=True))
                block.append(row)
                bounds = exact_interval(row, 127)
                shift = max(0, bounds[0]) if bounds is not None else 0
                step = 1 << shift
                qblock.append(tuple(nearest_even(value, step) for value in row))
                qheaders.append(shift)
            plane_values.append(tuple(block))
            rounded_values.append(tuple(qblock))
            headers.append(tuple(qheaders))
        temporal.append(plane_values)
        rounded.append(rounded_values)
        shifts.append(headers)
    assert all(abs(q) <= 127 for tap in rounded for plane in tap for col in plane for q in col)
    return temporal, rounded, shifts


def source_intervals(row, size, limit):
    return tuple(exact_interval(values, limit) for values in chunks(row, size))


def weight_intervals(kernels, size, limit):
    return tuple(source_intervals(column, size, limit) for column in kernels)


def opposite(intervals):
    return tuple(tuple(None if box is None else (-box[1], -box[0]) for box in row) for row in intervals)


def feasible(rows, columns, groups):
    return common_template((*opposite(columns), *rows), ((0, 0),) + (None,) * (groups - 1))


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def verify(left, kernels, rows, columns, groups, shifts, width, left_limit, right_limit, headers=None):
    # A stable subset of columns exercises the recoding arithmetic. The
    # feasibility test includes every column in the panel.
    right_indices = (0, len(kernels) // 2, len(kernels) - 1)
    tested = 0
    for activation, observed in zip(left, rows, strict=True):
        base = row_exponent(observed, shifts)
        assert base is not None
        lhs = [scaled_integer(value, base + shifts[i // width]) for i, value in enumerate(activation)]
        assert len(shifts) == groups and all(abs(value) <= left_limit for value in lhs)
        for n in right_indices:
            kernel = kernels[n]
            inverse = tuple(-shift for shift in shifts)
            restored = row_exponent(columns[n], inverse) if headers is None else headers[n]
            assert restored is not None
            rhs = [scaled_integer(value, restored - shifts[i // width]) for i, value in enumerate(kernel)]
            assert all(abs(value) <= right_limit for value in rhs)
            assert scaled_integer(dot(lhs, rhs), -base - restored) == dot(activation, kernel)
            tested += 1
    return tested


def header_bounds(column, shifts):
    intervals = [(box[0] + shift, box[1] + shift)
                 for box, shift in zip(column, shifts, strict=True) if box is not None]
    return (max(low for low, _ in intervals), min(high for _, high in intervals)) if intervals else None


def preserve_groups(columns, previous, old_shifts, new_shifts):
    bounds = [header_bounds(column, new_shifts) for column in columns]
    shifts = tuple(new - old for new, old in zip(new_shifts, old_shifts, strict=True))
    groups = len(shifts)
    allowed = [None if interval is None else (interval[0] - header, interval[1] - header)
               for interval, header in zip(bounds, previous, strict=True)]
    if all(all(box is not None for box in column) for column in columns):
        common = (max(box[0] for box in allowed), min(box[1] for box in allowed))
        candidates = Counter(shift for shift in shifts if is_legal(common, shift))
        if candidates:
            choice = candidates.most_common(1)[0][0]
            return tuple(value + choice for value in previous), groups - candidates[choice]
        return tuple(box[0] for box in bounds), groups

    # Sparse columns can preserve different shift classes. Eight groups in
    # the replay permit exact subset search at whole-group write granularity.
    ranked = sorted(range(1 << groups), key=int.bit_count, reverse=True)
    for keep in ranked:
        headers = []
        for column, interval, header in zip(columns, allowed, previous, strict=True):
            pinned = {shifts[g] for g, box in enumerate(column) if box is not None and keep >> g & 1}
            if len(pinned) > 1 or any(not is_legal(interval, value) for value in pinned):
                break
            offset = next(iter(pinned)) if pinned else (interval[0] if interval is not None else 0)
            headers.append(header + offset)
        if len(headers) == len(columns):
            return tuple(headers), groups - keep.bit_count()
    raise AssertionError("known feasible group profile lacks output exponents")


def changed_groups(columns, previous, headers, old_shifts, new_shifts):
    return sum(any(column[g] is not None and new - old != shift_change
                   for column, old, new in zip(columns, previous, headers, strict=True))
               for g, shift_change in enumerate(new - old for new, old in zip(new_shifts, old_shifts, strict=True)))


def replay_edits(left, kernels, rows, columns, groups, weight_only, width):
    zero = (0,) * groups
    shifts = zero if all(row_exponent(column, zero) is not None for column in columns) else weight_only
    headers = tuple(0 if box is None else box[0] for box in (header_bounds(column, shifts) for column in columns))
    counts = Counter(edit_profiles=1)
    for source, row in zip(left, rows, strict=True):
        if row_exponent(row, shifts) is not None:
            counts["edit_rows_reused"] += 1
            continue
        candidate = feasible((row,), columns, groups)
        if candidate is None:
            counts["edit_rows_outside_menu"] += 1
            continue
        current, minimum_writes = preserve_groups(columns, headers, shifts, candidate)
        actual = changed_groups(columns, headers, current, shifts, candidate)
        assert actual == minimum_writes
        counts["edit_switches"] += 1
        counts["edit_groups_full_reload"] += groups
        counts["edit_groups_written"] += actual
        counts["edit_dots_verified"] += verify((source,), kernels, (row,), columns, groups, candidate, width, 7, 127, current)
        shifts, headers = candidate, current
    return counts


def cohort(left, kernels, width, left_limit, right_limit):
    groups = CHANNELS // width
    rows = tuple(source_intervals(value, width, left_limit) for value in left)
    columns = weight_intervals(kernels, width, right_limit)
    weight_only = feasible((), columns, groups)
    counts = Counter(cohorts=1, rows=len(rows), rhs_only=int(weight_only is not None),
                     rhs_zero_shift=int(all(row_exponent(row, (0,) * groups) is not None for row in columns)))
    if weight_only is None:
        return counts
    counts["rhs_group_local"] = sum(all(box is None or box[0] <= box[1] for box in row) for row in columns)
    counts["fixed_rhs_rows"] = sum(row_exponent(row, weight_only) is not None for row in rows)
    counts["zero_shift_rows"] = (sum(row_exponent(row, (0,) * groups) is not None for row in rows)
                                 if counts["rhs_zero_shift"] else 0)
    counts["individual_rows"] = sum(feasible((row,), columns, groups) is not None for row in rows)
    shifts = feasible(rows, columns, groups)
    counts["joint"] = int(shifts is not None)
    if shifts is not None:
        counts["verified_dots"] = verify(left, kernels, rows, columns, groups, shifts, width, left_limit, right_limit)
    if (width, left_limit, right_limit) == (32, 7, 127):
        counts.update(replay_edits(left, kernels, rows, columns, groups, weight_only, width))
    return counts


def outputs(direct, temporal, weights, winograd, rounded, headers, exponents):
    reference, transformed, narrowed = ([0] * (2 * CHANNELS) for _ in range(3))
    base = min(power for tap in exponents for power in tap)
    for tap in range(TAPS):
        for out in range(CHANNELS):
            shift = exponents[tap][out] - base
            reference_terms = [dot(direct[tap][time + dt], weights[tap][dt][out])
                               for time, dt in product(range(2), range(3))]
            planes = [dot(temporal[tap][p], winograd[tap][p][out]) for p in range(4)]
            qplanes = [dot(temporal[tap][p], rounded[tap][p][out]) << headers[tap][p][out] for p in range(4)]
            for time in range(2):
                index = time * CHANNELS + out
                reference[index] += sum(reference_terms[time * 3:time * 3 + 3]) << (shift + 1)
                transformed[index] += linear(planes, tuple(enumerate(AT[time]))) << shift
                narrowed[index] += linear(qplanes, tuple(enumerate(AT[time]))) << shift
    assert reference == transformed
    return reference, narrowed, UNIT + base - 1


def verify_physical_scale(tile, weights, winograd, rounded, headers, exponents):
    direct, temporal = prepared_sources(tile)
    reference, _, unit = outputs(direct, temporal, weights, winograd, rounded, headers, exponents)
    for time, out in ((0, 0), (1, PANEL), (1, CHANNELS - 1)):
        terms = []
        for tap, dt in product(range(TAPS), range(3)):
            exponent = exponents[tap][out]
            for x, w in zip(direct[tap][time + dt], weights[tap][dt][out], strict=True):
                terms.append(ldexp(float(x), UNIT) * ldexp(float(w), exponent))
        assert isclose(ldexp(float(reference[time * CHANNELS + out]), unit), fsum(terms),
                       rel_tol=1e-12, abs_tol=1e-12)
    return 3


def normalized(rows):
    result = []
    for row in chunks(rows, CHANNELS):
        norm = sqrt(fsum(value * value for value in row))
        result.extend(CHANNELS**0.5 * (value / max(norm, 1e-12)) for value in row)
    return result


def powers(expected, actual, exponent):
    expected = [ldexp(float(value), exponent) for value in expected]
    actual = [ldexp(float(value), exponent) for value in actual]
    result = {}
    for name, a, b in (("linear", expected, actual), ("channel_norm", normalized(expected), normalized(actual))):
        result[name + "/reference"] = fsum(value * value for value in a)
        result[name + "/error"] = fsum((x - y)**2 for x, y in zip(a, b, strict=True))
    return result


def audit(spec):
    counts = defaultdict(Counter)
    ledger = defaultdict(Counter)
    by_layer = defaultdict(list)
    physical_scale_checks = 0
    for layer, call in spec["pairs"]:
        capture = load(spec, f"{spec['capture']}/samples/call-{call:04d}.npz")
        by_layer[layer].extend(source_tiles(capture))
    for layer, tiles in sorted(by_layer.items()):
        weights, exponents = load_weights(load(spec, f"{spec['weights']}/layer{layer:03d}-weights.npz"))
        winograd, rounded, headers = prepared_weights(weights)
        physical_scale_checks += verify_physical_scale(tiles[0], weights, winograd, rounded, headers, exponents)
        raw_outputs = [outputs(*prepared_sources(tile), weights, winograd, rounded, headers, exponents)[0]
                       for tile in tiles]
        for width in (256, 32):
            encoded = [prepared_sources(encoded_source(tile, width)) for tile in tiles]
            for raw, (direct, temporal) in zip(raw_outputs, encoded, strict=True):
                reference, narrowed, unit = outputs(direct, temporal, weights, winograd, rounded, headers, exponents)
                ledger[f"{layer}/source{width}/source_only"].update(powers(raw, reference, unit))
                ledger[f"{layer}/source{width}/rhs_rounding"].update(powers(reference, narrowed, unit))
                ledger[f"{layer}/source{width}/total_rounded"].update(powers(raw, narrowed, unit))
            for (route, bank, weight_limit), bits in product(
                    (("im2col", weights, 127), ("winograd-exact", winograd, 127),
                     ("winograd-wide-control", winograd, 511), ("winograd-rounded", rounded, 127)), (4, 8)):
                for tap, plane, begin in product(range(TAPS), range(3 if route == "im2col" else 4), (0, PANEL)):
                    if route == "im2col":
                        left = [direct[tap][plane + t] for direct, _ in encoded for t in range(2)]
                    else:
                        left = [temporal[tap][plane] for _, temporal in encoded]
                    result = cohort(left, bank[tap][plane][begin:begin + PANEL], width, (1 << (bits - 1)) - 1, weight_limit)
                    counts[f"{layer}/{route}/source{width}/int{bits}"].update(result)
    return dict(counts=counts, errors=ledger, physical_scale_checks=physical_scale_checks,
                layers={layer: len(tiles) for layer, tiles in by_layer.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(json.loads(PROTOCOL.read_bytes()))
    assert result["layers"] == {14: 8, 17: 8, 18: 8}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("Verified temporal convolution identities for 24 archived Wan source tiles and two N128 panels.")


if __name__ == "__main__":
    main()
