"""Outward arithmetic for unanchored temporal FP8 code-cell certificates."""

from bisect import bisect_left
from itertools import product
from math import isqrt

from audit_wan_joint_temporal_cells import EPS_DENOMINATOR, GRID, distance_squared, norm_squared
from contrast_operand_lowering import rnd_div
from dyadic_activation_codebook import E4M3FN


def ceil(n, d):
    return -(-n // d)


def enclosing_cells(rows, encoded, packets, bits):
    """Closed midpoint cells clipped to extrema, without fixing their locations."""
    cells = []
    for row, (codes, common, shifts) in zip(rows, encoded, strict=True):
        ranges = []
        for (start, stop), shift in zip(packets, shifts, strict=True):
            low, high = min(row[start:stop]) << bits, max(row[start:stop]) << bits
            lev = tuple(x << (bits + shift - E4M3FN.fraction_bits) for x in E4M3FN.codes)
            lattice = tuple(-x for x in reversed(lev[1:])) + lev
            for x, q in zip(row[start:stop], codes[start:stop], strict=True):
                value = q << (bits - common)
                i = bisect_left(lattice, value)
                assert lattice[i] == value
                a = max(low, (lattice[i-1] + value) // 2) if i else low
                b = min(high, ceil(lattice[i+1] + value, 2)) if i + 1 < len(lattice) else high
                if not value:
                    a, b = (a, min(b, 0)) if x < 0 else (max(a, 0), b)
                assert a <= x << bits <= b
                ranges.append((a, b))
        cells.append(tuple(ranges))
    return tuple(cells)


def project_lane(raw, transformed):
    """Project the real joint code cell onto its four raw coordinates."""
    (a0, a1), (b0, b1), (c0, c1), (d0, d1) = raw
    (p0, p1), (s0, s1), (t0, t1), (z0, z1) = transformed
    b0, b1 = max(b0, d0+z0), min(b1, d1+z1)
    c0, c1 = max(c0, a0-p1), min(c1, a1-p0)
    low_b, high_b = max(b0, s0-c1, c0-t1, (s0-t1)//2), min(b1, s1-c0, c1-t0, ceil(s1-t0, 2))
    low_c, high_c = max(c0, s0-b1, b0+t0, (s0+t0)//2), min(c1, s1-b0, b1+t1, ceil(s1+t1, 2))
    return ((max(a0, low_c+p0), min(a1, high_c+p1)), (low_b, high_b), (low_c, high_c),
            (max(d0, low_b-z1), min(d1, high_b-z0)))


def joint_boxes(raw, planes):
    return tuple(zip(*(project_lane(a, b) for a, b in zip(zip(*raw, strict=True), zip(*planes, strict=True), strict=True)),
                     strict=True))


def compact_sum(values, peak):
    """A 7-bit magnitude and sign, with a covering power-of-two moment step."""
    exact = sum(values)
    cap = len(values) * peak
    step = 1 << (max(0, ceil(cap, 127)-1)).bit_length()
    symbol = rnd_div(exact, step)
    assert abs(symbol) <= 127
    decoded = symbol * step
    radius = ceil(step, 2)
    return exact, (decoded-radius, decoded+radius), step


def greedy(weights, ordered, gaps, cost, result):
    for j in ordered:
        if not cost:
            break
        used = min(gaps[j], cost)
        result += used * weights[j]
        cost -= used
    assert cost == 0
    return result


def group_bounds(weights, order, box, observations):
    """Exact box-plus-sum support, with all numbers on the outward lattice."""
    gaps = tuple(b-a for a, b in box)
    total_low = sum(a for a, _ in box)
    total_high = total_low + sum(gaps)
    base = sum(w*a for w, (a, _) in zip(weights, box, strict=True))
    favored_min, favored_max = 0, 0
    neg, pos = 0, 0
    for w, gap in zip(weights, gaps, strict=True):
        if w < 0:
            favored_min += gap
            neg += w * gap
        elif w > 0:
            favored_max += gap
            pos += w * gap
    bounds = [(base+neg, base+pos)]
    for a, b in observations:
        start, stop = max(a, total_low)-total_low, min(b, total_high)-total_low
        assert start <= stop
        want_lo = min(stop, max(start, favored_min))
        want_hi = min(stop, max(start, favored_max))
        low = base+neg if want_lo == favored_min else greedy(weights, order, gaps, want_lo, base)
        high = base+pos if want_hi == favored_max else greedy(weights, reversed(order), gaps, want_hi, base)
        bounds.append((low, high))
    return bounds


def rounding_budget(magnitude, count, exponent):
    error = 0
    for _ in range(count):
        # Bound each real RNE step using the next power-of-two grid.
        extra = 1 << max(0, (magnitude+error).bit_length()-25, -150-exponent)
        error += extra
    return error


def received_box(bounds, denominator):
    branches = []
    for branch in bounds:
        lo, hi = norm_squared(branch)
        min_d = EPS_DENOMINATOR * lo + len(branch)*denominator**2
        max_d = EPS_DENOMINATOR * hi + len(branch)*denominator**2
        projected = []
        for a,b in branch:
            x = isqrt(EPS_DENOMINATOR * (a*GRID)**2 // (min_d if a < 0 else max_d))
            y = isqrt(EPS_DENOMINATOR * (b*GRID)**2 // (min_d if b > 0 else max_d))
            projected.append((-x-1 if a < 0 else x, y+1 if b >= 0 else -y))
        branches.append(projected)
    return tuple((c-b, d-a) for (a,b), (c,d) in zip(*branches, strict=True))


def verdict(reference, candidate, divisor):
    power = divisor**2
    worst_risk = sum(max(power*(x-y)**2 - x*x for x, y in product(p, q))
                     for p, q in zip(reference, candidate, strict=True))
    if worst_risk <= 0:
        return 'admit'
    lower, _ = distance_squared(reference, candidate)
    _, upper = norm_squared(reference)
    return 'reject' if power*lower > upper else 'unknown'


def controls():
    n = 0
    for weights in product((-3, -1, 0, 2), repeat=3):
        windows = [(-2, 1), (-1, 1), (0, 2)]
        order = sorted(range(3), key=weights.__getitem__)
        points = list(product(*(range(a,b+1) for a,b in windows)))
        for constraint in ((-3, 0), (1, 1), (0, 3)):
            ref = [sum(a*b for a,b in zip(weights, row, strict=True)) for row in points
                   if constraint[0] <= sum(row) <= constraint[1]]
            assert group_bounds(weights, order, windows, (constraint,))[1] == (min(ref), max(ref))
            n += 1
    raw = ((-4,4), (-3,1), (-1,4), (-2,3))
    for t in (0, 1, 2, 3):
        planes = ((-4,2), (-2,2+t), (-1,4), (-3,5))
        projected = project_lane(raw, planes)
        for a,b,c,d in product(*(range(x,y+1) for x,y in raw)):
            if all(x <= v <= y for v,(x,y) in zip((a-c,b+c,c-b,b-d), planes, strict=True)):
                assert all(x <= v <= y for v,(x,y) in zip((a,b,c,d), projected, strict=True))
                n += 1
    assert verdict(((8, 8),), ((9, 9),), 8) == 'admit'
    assert verdict(((8, 8),), ((10, 10),), 8) == 'reject'
    assert verdict(((8, 8),), ((8, 10),), 8) == 'unknown'
    return n+3
