"""Produce checked lower bounds on a reference scale with optional tapped dots."""

from itertools import product

from bf16_common_lattice import grouped
from conv_budgeted_issues import blocks, weights


FLOOR = 1 << 151


def archive_inputs(source):
    raw = {}
    for capture in source["archives"]:
        for key, pairs in grouped(capture, source):
            assert all(value & 65535 == 0 for pair in pairs for value in pair)
            raw[key] = [(first >> 16, second >> 16) for first, second in pairs]
    return raw


def intervals(values, kernels, lanes):
    """Integer twice-dot intervals over static per-block weight ranges."""
    terms = [(sum(row), sum(map(abs, row))) for i in range(0, len(values), lanes)
             for row in (values[i:i+lanes],)]
    result = []
    for kernel in kernels:
        lower = upper = 0
        for i, (signed, mass) in enumerate(terms):
            group = kernel[i*lanes:(i+1)*lanes]
            low, high = min(group), max(group)
            middle = (low+high)*signed
            radius = (high-low)*mass
            lower += middle-radius
            upper += middle+radius
        result.append((lower, upper))
    return result


def observe(raw, family, source, lanes, probe_counts):
    outputs = source["active_outputs"]
    filters = weights(source["channels_per_band"], outputs, family)
    taps = {(site, tap): (values, kernels) for (site, tap), (values, kernels, _)
            in zip(product(range(4), range(9)), blocks(raw, filters, outputs, "im2col"), strict=True)}
    boxes = {place: intervals(*operand, lanes) for place, operand in taps.items()}
    active = [[[
        sum(boxes[site, tap][out][side] for tap in range(9)) for side in range(2)]
        for out in range(outputs)] for site in range(4)]
    site = max(range(4), key=lambda k: max(abs(bound) for row in active[k] for bound in row))
    order = sorted(range(9), key=lambda tap: (-max(hi-lo for lo, hi in boxes[site, tap]), tap))

    def lower():
        return max(FLOOR, max(max(lo, -hi, 0) for row in active for lo, hi in row))

    result = {0: lower()}
    for n, tap in enumerate(order, 1):
        values, kernels = taps[site, tap]
        products = [2*sum(x*w for x, w in zip(values, row, strict=True)) for row in kernels]
        for out, value in enumerate(products):
            lo, hi = boxes[site, tap][out]
            assert lo <= value <= hi
            active[site][out][0] += value-lo
            active[site][out][1] += value-hi
        if n in probe_counts:
            result[n] = lower()
    return dict(site=site, order=order, scale=result)
