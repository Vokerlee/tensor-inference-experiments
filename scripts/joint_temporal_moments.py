"""Optimize opposite lane changes with invariant joint packet moments."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product

from joint_temporal_cells import containing, coordinate_choices, nearest_coordinate, score, support, winograd


CURVATURE = (1, -2, 1)


@dataclass(frozen=True)
class ObservedLane:
    raw: tuple
    planes: tuple
    cells: tuple
    plane_cells: tuple
    residuals: tuple


@dataclass(frozen=True)
class MomentPair:
    front: int
    back: int
    grids: tuple
    choices: list


@dataclass(frozen=True)
class MomentTriple:
    indices: tuple
    grids: tuple
    choices: list


def pair_intervals(a, b, left, right):
    return tuple((max(lo - x, y - hi2), min(hi - x, y - lo2))
                 for x, y, (lo, hi), (lo2, hi2) in zip(a, b, left, right, strict=True))


def signed_region(bounds, left, right, units):
    """Keep both residuals in their original common orthant."""
    result = []
    for (lo, hi), x, y, unit in zip(bounds, left, right, units, strict=True):
        if x >= 0 and y >= 0:
            lo, hi = max(lo, -(-(-x) // unit)), min(hi, y // unit)
        elif x <= 0 and y <= 0:
            lo, hi = max(lo, -(-y // unit)), min(hi, -x // unit)
        else:
            lo = hi = 0
        result.append((lo, hi))
    return tuple(result)


def exact_pair(grid, native, a, b, units, preserve_l1):
    raw = pair_intervals(a.raw, b.raw, a.cells, b.cells)
    planes = pair_intervals(a.planes, b.planes, a.plane_cells, b.plane_cells)
    if preserve_l1:
        raw = signed_region(raw, a.residuals[:4], b.residuals[:4], units[:4])
        planes = signed_region(planes, a.residuals[4:], b.residuals[4:], units[4:])
    grids = []
    for x, y, (lo, hi) in zip(a.raw, b.raw, raw, strict=True):
        start, stop = containing(grid, (x + lo, x + hi))
        options = [v - x for v in grid[start:stop] if x + y - v in native]
        assert 0 in options
        grids.append(options)
    return tuple(grids), coordinate_choices(grids, raw, planes, (0,) * 4)


def direction_pairs(grid, native, lanes, units, direction, grain, l1):
    pairs = []
    exact = 0
    for start in range(0, len(lanes), grain):
        stop = min(start + grain, len(lanes))
        grouped = defaultdict(list)
        for i in range(start, stop):
            orthant = tuple((v > 0) - (v < 0) for v in lanes[i].residuals) if l1 else ()
            grouped[orthant].append(i)
        for group in grouped.values():
            if len(group) < 2:
                continue
            width = max(range(4), key=lambda k: max(direction[i][k] for i in group) - min(direction[i][k] for i in group))
            order = sorted(group, key=lambda lane: direction[lane][width])
            for i, j in zip(order[:len(order)//2], reversed(order[-(len(order)//2):]), strict=True):
                grids, (choices, complete) = exact_pair(grid, native, lanes[i], lanes[j], units, l1)
                pairs.append(MomentPair(i, j, grids, choices))
                exact += complete
    return pairs, exact


def pair_deltas(pairs, direction, sense):
    offsets = []
    for pair in pairs:
        gradient = tuple(sense * (a - b) for a, b in zip(direction[pair.front], direction[pair.back], strict=True))
        delta = support(pair.choices, gradient)
        assert score(gradient, delta) >= 0
        offsets.append(delta)
    return offsets


def apply_pairs(lanes, pairs, offsets, numerator, divisor):
    result = [lane.raw for lane in lanes]
    for pair, delta in zip(pairs, offsets, strict=True):
        if numerator != divisor and any(delta):
            delta = nearest_coordinate(pair.grids, pair.choices, (0,) * 4, delta, numerator, divisor)
        i, j = pair.front, pair.back
        result[i] = tuple(x + d for x, d in zip(result[i], delta, strict=True))
        result[j] = tuple(x - d for x, d in zip(result[j], delta, strict=True))
    return result


def scaled_interval(value, bounds, factor):
    lo, hi = bounds if factor > 0 else bounds[::-1]
    return -(-(lo - value) // factor), (hi - value) // factor


def stencil_intervals(values, bounds):
    result = []
    for row, intervals in zip(zip(*values, strict=True), zip(*bounds, strict=True), strict=True):
        parts = [scaled_interval(x, interval, k) for x, interval, k in zip(row, intervals, CURVATURE, strict=True)]
        result.append((max(lo for lo, _ in parts), min(hi for _, hi in parts)))
    return tuple(result)


def exact_triple(grid, native, lanes):
    raw = stencil_intervals([lane.raw for lane in lanes], [lane.cells for lane in lanes])
    transformed = stencil_intervals([lane.planes for lane in lanes], [lane.plane_cells for lane in lanes])
    grids = []
    for (a, b, c), (lo, hi) in zip(zip(*(lane.raw for lane in lanes), strict=True), raw, strict=True):
        first, last = containing(grid, (a + lo, a + hi))
        options = [v - a for v in grid[first:last] if b - 2 * (v - a) in native and c + v - a in native]
        assert 0 in options
        grids.append(options)
    return tuple(grids), coordinate_choices(grids, raw, transformed, (0,) * 4)


def regular_triples(grid, native, lanes, grain):
    result = []
    count = 0
    for start in range(0, len(lanes), grain):
        spacing = min(grain, len(lanes) - start) // 3
        for i in range(start, start + spacing):
            locations = i, i + spacing, i + 2 * spacing
            grids, (choices, exact) = exact_triple(grid, native, [lanes[k] for k in locations])
            result.append(MomentTriple(locations, grids, choices))
            count += exact
    return result, count


def triple_deltas(triples, direction, sense):
    result = []
    for triple in triples:
        coeff = zip(*(direction[i] for i in triple.indices), strict=True)
        gradient = tuple(sense * sum(a * b for a, b in zip(row, CURVATURE, strict=True)) for row in coeff)
        delta = support(triple.choices, gradient)
        assert score(gradient, delta) >= 0
        result.append(delta)
    return result


def apply_triples(lanes, triples, offsets, numerator, divisor):
    result = [lane.raw for lane in lanes]
    for triple, delta in zip(triples, offsets, strict=True):
        if numerator != divisor and any(delta):
            delta = nearest_coordinate(triple.grids, triple.choices, (0,) * 4, delta, numerator, divisor)
        for index, coefficient in zip(triple.indices, CURVATURE, strict=True):
            result[index] = tuple(x + coefficient * d for x, d in zip(result[index], delta, strict=True))
    return result


def controls():
    grid = tuple(range(-4, 5))
    native = set(grid)
    checked = 0
    bounds = ((-3, 3),) * 4
    t_bounds = ((-5, 5),) * 4
    for left, right in product(((1, 0, 1, 0), (0, 1, 1, -1), (2, 1, 2, 1)), repeat=2):
        a = ObservedLane(left, winograd(left), bounds, t_bounds, left + winograd(left))
        b = ObservedLane(right, winograd(right), bounds, t_bounds, right + winograd(right))
        units = (1,) * 8
        for l1 in (False, True):
            _, (choices, complete) = exact_pair(grid, native, a, b, units, l1)
            assert complete
            raw_delta = pair_intervals(a.raw, b.raw, a.cells, b.cells)
            plane_delta = pair_intervals(a.planes, b.planes, a.plane_cells, b.plane_cells)
            feasible = []
            for d in product(*(range(low, high+1) for low, high in raw_delta)):
                td = winograd(d)
                if not all(lo <= v <= hi for v, (lo, hi) in zip(td, plane_delta, strict=True)):
                    continue
                if l1 and not all((u + h) * u >= 0 and (v - h) * v >= 0 and abs(u + h) + abs(v - h) == abs(u) + abs(v)
                                  for u, v, h in zip(a.residuals, b.residuals, d + td, strict=True)):
                    continue
                feasible.append(d)
            for direction in ((1, 2, 0, 3), (-3, 4, 0, -2), (0, -1, 0, 0)):
                endpoint = support(choices, direction)
                assert endpoint in feasible
                # The L1 construction intentionally assumes a common orthant.
                if not l1 or all(x*y >= 0 for x, y in zip(a.residuals, b.residuals, strict=True)):
                    assert score(direction, endpoint) == max(score(direction, f) for f in feasible)
                checked += 1
    for mids in ((0, 0, 0, 0), (1, -1, 2, 1), (-1, 2, 0, -1)):
        raw = ((1, 0, 0, 1), mids, (0, 1, 1, 2))
        lanes = [ObservedLane(row, winograd(row), bounds, t_bounds, ()) for row in raw]
        _, (selected, complete) = exact_triple(grid, native, lanes)
        assert complete
        expected = []
        for d in product(grid, repeat=4):
            after = [tuple(x + k * b for x, b in zip(row, d, strict=True))
                     for row, k in zip(raw, CURVATURE, strict=True)]
            if all(all(lo <= x <= hi for x, (lo, hi) in zip(row, bounds, strict=True)) and
                   all(lo <= x <= hi for x, (lo, hi) in zip(winograd(row), t_bounds, strict=True)) for row in after):
                expected.append(d)
        for direction in ((1, 2, 0, 3), (-3, 4, 0, -2), (0, -1, 0, 0)):
            endpoint = support(selected, direction)
            assert endpoint in expected and score(direction, endpoint) == max(score(direction, f) for f in expected)
            checked += 1
    return checked
