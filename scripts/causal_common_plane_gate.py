"""Static-weight intervals for deferring the shared temporal Winograd plane."""

import gzip
from hashlib import sha256
from itertools import product
import json

from contrast_operand_lowering import INPUT, KERNEL_X2, dot, transform
from learned_wan_receiver_admission import LANES, PROTOCOL, files, wan_sources, wan_weights


def weight_signature(row, group):
    return tuple((sum(max(0, v) for v in group_values), sum(min(0, v) for v in group_values))
                 for start in range(0, len(row), group) for group_values in (row[start:start + group],))


def source_extrema(values, group):
    return tuple((min(chunk), max(chunk))
                 for start in range(0, len(values), group) for chunk in (values[start:start + group],))


def support(extrema, signatures):
    low = high = 0
    for (a, b), (positive, negative) in zip(extrema, signatures, strict=True):
        low += a * positive + b * negative
        high += b * positive + a * negative
    return low, high


def difference(a, b, common):
    return max(0, b + common) - max(0, a + common)


def flat_value(a, b, low, high):
    assert low <= high
    if low == high:
        return difference(a, b, low)
    if a == b or max(a, b) + high <= 0:
        return 0
    if min(a, b) + low >= 0:
        return b - a
    return None


def compile_bank(kernels):
    # Axes are temporal plane, spatial tap, output channel and input.
    taps = []
    for tap in range(9):
        columns = tuple(zip(kernels[tap], kernels[9 + tap], kernels[18 + tap], strict=True))
        taps.append(tuple(transform(KERNEL_X2, output) for output in columns))
    return taps


def exact_terms(frames, taps):
    ready = []
    pending = []
    for tap, filters in enumerate(taps):
        activations = transform(INPUT, tuple(frame[tap] for frame in frames))
        products = [tuple(dot(activations[plane], rows[plane]) for rows in filters) for plane in range(4)]
        left = tuple(a + b for a, b in zip(products[0], products[2], strict=True))
        right = tuple(-a - b for a, b in zip(products[2], products[3], strict=True))
        ready.append((left, right))
        pending.append((activations[1], tuple(rows[1] for rows in filters), products[1]))
    a, b = (tuple(map(sum, zip(*(item[i] for item in ready), strict=True))) for i in range(2))
    total = tuple(map(sum, zip(*(value for _, _, value in pending), strict=True)))
    return a, b, total, pending


def check_direct(frames, kernels, left, right, common):
    for lane in range(len(left)):
        left_ref = sum(dot(frames[t][tap], kernels[9 * t + tap][lane]) for t, tap in product(range(3), range(9)))
        right_ref = sum(dot(frames[t + 1][tap], kernels[9 * t + tap][lane]) for t, tap in product(range(3), range(9)))
        assert (2 * left_ref, 2 * right_ref) == (left[lane] + common[lane], right[lane] + common[lane])


def inspect(frames, kernels, taps):
    a, b, exact_common, pending = exact_terms(frames, taps)
    check_direct(frames, kernels, a, b, exact_common)
    truth = tuple(difference(x, y, value) for x, y, value in zip(a, b, exact_common, strict=True))
    results = []
    for group in (16, 64, 256):
        intervals = []
        for source, weights, actual in pending:
            extrema = source_extrema(source, group)
            bound = tuple(support(extrema, weight_signature(row, group)) for row in weights)
            assert all(lo <= x <= hi for x, (lo, hi) in zip(actual, bound, strict=True))
            intervals.append(bound)
        checks = []
        for prefix in range(len(pending) + 1):
            partial = [sum(tap[2][lane] for tap in pending[:prefix]) for lane in range(len(a))]
            margin = [(
                partial[lane] + sum(tap[lane][0] for tap in intervals[prefix:]),
                partial[lane] + sum(tap[lane][1] for tap in intervals[prefix:]),
            ) for lane in range(len(a))]
            flat = tuple(flat_value(x, y, lo, hi) for x, y, (lo, hi) in zip(a, b, margin, strict=True))
            assert all(value is None or value == ref for value, ref in zip(flat, truth, strict=True))
            actual = tuple(difference(x, y, known) for x, y, known in zip(a, b, partial, strict=True))
            checks.append(dict(prefix=prefix, flat_lanes=sum(value is not None for value in flat),
                               flat_zero_fill_lanes=sum(value is not None and value == got
                                                        for value, got in zip(flat, actual, strict=True)),
                               oracle_zero_fill_lanes=sum(x == y for x, y in zip(actual, truth, strict=True))))
        first = next(row["prefix"] for row in checks if row["flat_lanes"] == len(a))
        sign_products = 4 * len(pending) * (LANES // group) * len(a)
        bound_adds = 4 * len(pending) * (LANES // group) * len(a)
        comparisons = 2 * len(pending) * (LANES - LANES // group)
        results.append(dict(group=group, first_certified_stop=first, saved_issues=len(pending) - first,
                            range_products=sign_products, range_additions=bound_adds,
                            extrema_comparisons=comparisons, per_prefix=checks))
    return results


def controls():
    checked = 0
    example = dict(left=1, right=2, interval=(-6, -4))
    assert flat_value(1, 2, -6, -4) == 0 and difference(1, 2, 0) == 1
    for a, b, lower, upper in product(range(-4, 5), repeat=4):
        if lower > upper:
            continue
        truth = {difference(a, b, c) for c in range(lower, upper + 1)}
        value = flat_value(a, b, lower, upper)
        assert value == (next(iter(truth)) if len(truth) == 1 else None)
        checked += 1
    return dict(checked=checked, witness=example)


def study():
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    frozen = files(spec)
    capture_bytes = gzip.decompress(frozen[spec["capture"] + "/report.json.gz"])
    capture = json.loads(capture_bytes)
    bank = json.loads(gzip.decompress(frozen[spec["weights"] + "/report.json.gz"]))
    assert bank["capture_sha256"] == sha256(capture_bytes).hexdigest()
    rows = []
    cache = {}
    for layer, call in spec["pairs"]:
        native, weight = capture["calls"][call], bank["layers"][layer]
        assert native["layer"] == weight["layer"]
        if layer not in cache:
            path = spec["weights"] + "/" + weight["file"]
            assert sha256(frozen[path]).hexdigest() == weight["sha256"]
            kernels, unit = wan_weights(frozen[path], spec["outputs"])
            cache = {layer: (kernels, compile_bank(kernels), unit)}
        kernels, taps, unit = cache[layer]
        path = spec["capture"] + "/" + native["arrays"]
        assert sha256(frozen[path]).hexdigest() == native["arrays_sha256"]
        pair, position, frames = next(wan_sources(frozen[path], (5,)))
        rows.append(dict(call=call, temporal_pair=pair, position=position, unit=unit - 1,
                         outputs=spec["outputs"], gates=inspect(frames, kernels, taps)))
    return dict(protocol=sha256(protocol).hexdigest(), controls=controls(), records=rows)
