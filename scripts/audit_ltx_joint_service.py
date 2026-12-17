"""Find fixed lowering crossovers in issue and RHS load service together."""

from collections import defaultdict
from dataclasses import asdict
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import lcm

from ltx_banked_lowering_schedule import MODES, RESULT_BYTES, feed, norm_completion, service
from parametric_issue_schedule import completion, policy_intervals, recover
from parametric_service_planes import Plane, area, compare_planes, recover_planes


LOW, HIGH = Fraction(1, 2), Fraction(8)
BOX = ((LOW, Fraction(0)), (HIGH, Fraction(0)), (HIGH, Fraction(18)), (LOW, Fraction(18)))
LOAD_SCENARIOS = (0, 1, 3, 9, 18)


def synthetic_controls():
    probes = tuple(product((Fraction(1, 2), Fraction(2, 3), Fraction(1), Fraction(5, 2), Fraction(8)),
                           (Fraction(0), Fraction(7, 3), Fraction(9), Fraction(18))))
    count = 0
    for a, b, c in product(range(0, 28, 8), repeat=3):
        planes = (Plane(a, 0, 3), Plane(b, 5, 1), Plane(c, 8, 0), Plane(2, 1, 4))
        replay = lambda point: max(plane(point) for plane in planes)
        fitted = recover_planes(replay, 8, 4, BOX)
        for point in probes:
            assert max(line(point) for line in fitted) == replay(point)
            count += 1
        other = (Plane(c, 1, 2), Plane(a, 6, 2))
        regions = tuple(compare_planes(fitted, other, BOX))
        assert sum(area(shape) for _, shape in regions) == area(BOX)
    return count


def fit(channels, panels, mode, capacity, order, normalized):
    key = (mode, "aligned", "split", 1, 1)
    link, inverse = 4, "local"
    plan, _ = feed(mode, channels, "aligned", False, 1, 1)
    issues = panels * sum(map(len, plan))
    base = service(key, channels, panels, order, 1, link, inverse, capacity)
    loads = base["rhs_loads"]

    @lru_cache(maxsize=None)
    def replay(point):
        p, q = point
        scale = lcm(p.denominator, q.denominator)
        row = service(key, channels, panels, order, int(p * scale), link, inverse, capacity, scale, int(q * scale))
        assert row["rhs_loads"] == loads and row["result_record"] == base["result_record"]
        ticks = norm_completion(row, panels, scale) if normalized else row["last_spatial_group"]
        return Fraction(ticks, scale)

    planes = recover_planes(replay, issues, loads, BOX)
    probes = product((LOW, Fraction(3, 4), Fraction(1), Fraction(4), HIGH), map(Fraction, LOAD_SCENARIOS))
    for point in probes:
        assert max(plane(point) for plane in planes) == replay(point)
    assert replay((Fraction(1), Fraction(9))) == (
        norm_completion(base, panels) if normalized else base["last_spatial_group"]
    )
    slices = {}
    for rate in LOAD_SCENARIOS:
        lines = recover(lambda p: replay((p, Fraction(rate))), issues, LOW, HIGH)
        slices[rate] = lines
    return planes, slices, issues, loads, replay.cache_info().misses


def measure():
    cases = []
    profiles = (
        (128, 1, 2**16, ("panel-major", "panel-major"), False),
        (128, 1, RESULT_BYTES, ("panel-major", "panel-major"), True),
        (1024, 8, 2**14, ("weight-major/8", "weight-major/1"), False),
        (1024, 8, RESULT_BYTES, ("weight-major/8", "weight-major/8"), False),
        (1024, 8, RESULT_BYTES, ("weight-major/8", "weight-major/8"), True),
    )
    for channels, panels, capacity, orders, normalized in profiles:
        available = capacity - (32 * panels * 512 if normalized else 0)
        fits = [fit(channels, panels, mode, available, order, normalized)
                for mode, order in zip(MODES, orders, strict=True)]
        direct, winograd = (row[0] for row in fits)
        polygons = []
        shares = defaultdict(Fraction)
        for route, polygon in compare_planes(direct, winograd, BOX):
            patches = str(area(polygon))
            shares[route] += area(polygon)
            polygons.append(dict(route=route, area=patches, vertices=[[str(x), str(y)] for x, y in polygon]))
        assert sum(shares.values()) == area(BOX)
        slices = {}
        for rate in LOAD_SCENARIOS:
            curves = [(mode, data[1][rate]) for mode, data in zip(MODES, fits, strict=True)]
            intervals, at_high = policy_intervals(curves, LOW, HIGH)
            for x, right, _, _ in intervals:
                midpoint = (x + right) / 2
                for (_, lines), plane in zip(curves, (direct, winograd), strict=True):
                    for point in (x, midpoint, right):
                        assert completion(lines, point) == max(item((point, Fraction(rate))) for item in plane)
            slices[rate] = dict(
                intervals=[[str(a), str(b), at, inside] for a, b, at, inside in intervals], high=at_high
            )
        cases.append(dict(channels=channels, panels=panels, capacity=capacity, orders=orders,
                          normalized=normalized, active_rhs_and_issue=[list(data[2:4]) for data in fits],
                          baseline=dict(zip(MODES, [[asdict(plane) for plane in row[0]] for row in fits], strict=True)),
                          area={key: str(value) for key, value in shares.items()}, regions=polygons, slices=slices,
                          oracle_calls=sum(row[4] for row in fits)))
    return dict(controls=synthetic_controls(), box=[[str(x), str(y)] for x, y in BOX], cases=cases)
