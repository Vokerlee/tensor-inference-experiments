"""Finite joint support of raw and temporal Winograd quantizer cells."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import product

from contrast_operand_lowering import INPUT
from conv_lattice_promotion import raw_integer
from dyadic_activation_codebook import E4M3FN


WIDTH = 256
MIDDLE_LIMIT = 1024


def winograd(values):
    a, b, c, d = values
    return a - c, b + c, c - b, b - d


def spans(width):
    return tuple((start, min(start + WIDTH, width)) for start in range(0, width, WIDTH))


def native_grid(shift):
    divisor = 1 << shift
    positive = tuple(value // divisor for code in range(1, 0x7f80)
                     if (value := raw_integer(code)) % divisor == 0)
    return tuple(-value for value in reversed(positive)) + (0,) + positive


def encode(rows, packets):
    return tuple(E4M3FN.packet_row(row, packets) for row in rows)


def integer_cells(rows, encoded, packets):
    """Use exact tie cells and pin one location of each per-stream extremum."""
    result = []
    for row, (codes, common, _) in zip(rows, encoded, strict=True):
        unit = 1 << common
        lo, hi = E4M3FN.signed_cells(tuple(x * unit for x in row), codes, packets, (1,) * len(row), common)
        bounds = [(-(-(q - b) // unit), (q - a) // unit) for q, a, b in zip(codes, lo, hi, strict=True)]
        for start, stop in packets:
            lane_range = range(start, stop)
            for selector in (min, max):
                anchor = selector(lane_range, key=row.__getitem__)
                bounds[anchor] = (row[anchor], row[anchor])
        assert all(a <= x <= b for x, (a, b) in zip(row, bounds, strict=True))
        result.append(bounds)
    return tuple(result)


def containing(grid, bounds):
    low, high = bounds
    return bisect_left(grid, low), bisect_right(grid, high)


def representable_extrema(grid, bounds):
    start, stop = containing(grid, bounds)
    return (grid[start], grid[stop - 1]) if start < stop else None


def thin(values, original, limit):
    if len(values) <= limit:
        return values
    return sorted({original, *(values[i * (len(values) - 1) // (limit - 1)] for i in range(limit))})


def middle_choices(grid, raw, plane, captured, limit=MIDDLE_LIMIT):
    """Enumerate feasible middle pairs and exact native outer endpoints."""
    return coordinate_choices((grid,) * 4, raw, plane, captured, limit)


def coordinate_choices(grids, raw, plane, captured, limit=MIDDLE_LIMIT):
    """The four raw coordinates may each have a different sorted lattice."""
    grid_a, grid_b, grid_c, grid_d = grids
    (x0lo, x0hi), (x1lo, x1hi), (x2lo, x2hi), (x3lo, x3hi) = raw
    (p0lo, p0hi), (p1lo, p1hi), (p2lo, p2hi), (p3lo, p3hi) = plane
    # These intervals are necessary for the existence of the two outer coordinates.
    lo1, hi1 = containing(grid_b, (max(x1lo, x3lo + p3lo), min(x1hi, x3hi + p3hi)))
    lo2, hi2 = containing(grid_c, (max(x2lo, x0lo - p0hi), min(x2hi, x0hi - p0lo)))
    first, second = grid_b[lo1:hi1], grid_c[lo2:hi2]
    complete = len(first) * len(second) <= limit
    if not complete:
        side = 31
        first, second = thin(first, captured[1], side), thin(second, captured[2], side)

    choices = []
    for b in first:
        outer_d = representable_extrema(grid_d, (max(x3lo, b - p3hi), min(x3hi, b - p3lo)))
        if outer_d is None:
            continue
        start, stop = containing(second, (max(p1lo - b, p2lo + b), min(p1hi - b, p2hi + b)))
        for c in second[start:stop]:
            outer_a = representable_extrema(grid_a, (max(x0lo, c + p0lo), min(x0hi, c + p0hi)))
            if outer_a is not None:
                choices.append((b, c, outer_a, outer_d))
    assert choices
    return choices, complete


def score(direction, lane):
    return sum(a * b for a, b in zip(direction, lane, strict=True))


def support(choices, direction):
    """Maximize one affine functional over the retained middle grid."""
    u, v, w, z = direction
    best = None
    top = None
    for b, c, bounds_a, bounds_d in choices:
        a = bounds_a[int(u >= 0)]
        d = bounds_d[int(z >= 0)]
        value = u * a + v * b + w * c + z * d
        if top is None or value > top:
            best, top = (a, b, c, d), value
    return best


def nearest_outer(grid, bounds, target, divisor):
    low, high = containing(grid, bounds)
    center = bisect_left(grid, -(-target // divisor), low, high)
    choices = (grid[i] for i in (center - 1, center) if low <= i < high)
    return min(choices, key=lambda x: abs(divisor * x - target))


def nearest_joint(grid, choices, original, endpoint, numerator, divisor):
    """Find the retained native lane nearest to an affine target in L1."""
    return nearest_coordinate((grid,) * 4, choices, original, endpoint, numerator, divisor)


def nearest_coordinate(grids, choices, original, endpoint, numerator, divisor):
    target = tuple((divisor - numerator) * a + numerator * b for a, b in zip(original, endpoint, strict=True))
    tx0, tx1, tx2, tx3 = target
    best = original
    cost = sum(abs(divisor * a - b) for a, b in zip(original, target, strict=True))
    for b, c, bounds_a, bounds_d in choices:
        middle = abs(divisor * b - tx1) + abs(divisor * c - tx2)
        if middle < cost:
            a = nearest_outer(grids[0], bounds_a, tx0, divisor)
            d = nearest_outer(grids[3], bounds_d, tx3, divisor)
            value = middle + abs(divisor * a - tx0) + abs(divisor * d - tx3)
            if value < cost:
                best, cost = (a, b, c, d), value
    return best


def mirror_choices(grid, captured, transformed, raw_cells, plane_cells, raw_codes, plane_codes, raw_units, plane_units):
    original = tuple(captured)
    reflected = []
    for x, q, unit, (lo, hi) in zip(original, raw_codes, raw_units, raw_cells, strict=True):
        other, remainder = divmod(2 * q, unit)
        other -= x
        index = bisect_left(grid, other)
        legal = not remainder and lo <= other <= hi and index < len(grid) and grid[index] == other
        reflected.append((x, other) if legal and other != x else (x,))

    legal = []
    for candidate in product(*reflected):
        plane = winograd(candidate)
        if all(lo <= after <= hi and abs(after * unit - q) == abs(before * unit - q)
               for after, before, (lo, hi), q, unit in zip(plane, transformed, plane_cells, plane_codes, plane_units,
                                                            strict=True)):
            legal.append(candidate)
    assert original in legal
    return legal


def opposite_pairs(lanes, alternatives, packets):
    """Pair opposite offsets, keeping a disjoint set of legal joint toggles."""
    pairs = []
    for start, stop in packets:
        waiting = defaultdict(list)
        active = set()
        for i in range(start, stop):
            for after in alternatives[i]:
                diff = tuple(a - b for a, b in zip(after, lanes[i], strict=True))
                if not any(diff):
                    continue
                opposite = tuple(-x for x in diff)
                while waiting[opposite] and waiting[opposite][-1][0] not in active:
                    waiting[opposite].pop()
                if waiting[opposite]:
                    j, before = waiting[opposite].pop()
                    active.remove(j)
                    pairs.append((i, j, after, before))
                    break
            else:
                active.add(i)
                for after in alternatives[i]:
                    diff = tuple(a - b for a, b in zip(after, lanes[i], strict=True))
                    if any(diff):
                        waiting[diff].append((i, after))
    return pairs


def controls():
    grid = (-6, -3, -1, 0, 1, 2, 4, 5)
    raw_cases = (((-6, 5),) * 4, ((-6, 0), (-3, 5), (-1, 4), (0, 5)))
    checked = 0
    for raw, plane in product(raw_cases, (((-12, 12),) * 4, ((-4, 4), (-3, 1), (0, 4), (-4, 2)))):
        legal = [lane for lane in product(grid, repeat=4)
                 if all(lo <= x <= hi for x, (lo, hi) in zip(lane, raw, strict=True))
                 and all(lo <= x <= hi for x, (lo, hi) in zip(winograd(lane), plane, strict=True))]
        choices, complete = middle_choices(grid, raw, plane, legal[0])
        assert complete
        for direction in product((-3, 0, 5), repeat=4):
            winner = support(choices, direction)
            assert winner in legal and score(direction, winner) == max(score(direction, lane) for lane in legal)
            target = tuple(3 * a + b for a, b in zip(legal[0], winner, strict=True))
            nearest = nearest_joint(grid, choices, legal[0], winner, 1, 4)
            distance = lambda lane: sum(abs(4 * a - b) for a, b in zip(lane, target, strict=True))
            assert nearest in legal and distance(nearest) == min(map(distance, legal))
            checked += 2
    for lane in product((-1, 0, 2), repeat=4):
        assert winograd(lane) == tuple(score(a, lane) for a in INPUT)
        checked += 1
    options = mirror_choices(grid, (1, 1, 1, 1), (0, 2, 0, 0), ((0, 2),)*4, ((-2, 4),)*4,
                             (3, 3, 3, 3), (0, 6, 0, 0), (2,)*4, (2,)*4)
    assert set(options) == {(1, 1, 1, 1), (2, 2, 2, 2)}
    demo = [(1, 1, 1, 1), (2, 2, 2, 2), (2, 2, 2, 2)]
    assert len(opposite_pairs(demo, [options] * 3, ((0, 3),))) == 1
    return checked + 2
