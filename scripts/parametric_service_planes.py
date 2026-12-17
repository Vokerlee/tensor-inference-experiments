"""Exact fixed-schedule timing envelopes over two independent service costs."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import lcm


@dataclass(frozen=True)
class Plane:
    constant: int
    issues: int
    loads: int

    def __call__(self, point):
        issue, load = point
        return self.constant + self.issues * issue + self.loads * load


def area(polygon):
    if not polygon:
        return Fraction(0)
    return abs(sum(a[0] * b[1] - a[1] * b[0]
                   for a, b in zip(polygon, (*polygon[1:], polygon[0]), strict=True))) / 2


def clip(polygon, left, right):
    """Keep points where the left affine cost is at least the right."""
    if not polygon:
        return ()
    result = []
    for a, b in zip(polygon, (*polygon[1:], polygon[0]), strict=True):
        da, db = left(a) - right(a), left(b) - right(b)
        if da >= 0:
            result.append(a)
        if da * db < 0:
            weight = da / (da - db)
            result.append(tuple(x + (y - x) * weight for x, y in zip(a, b, strict=True)))
    return tuple(result)


def regions(planes, polygon):
    for plane in planes:
        inside = polygon
        for other in planes:
            if other != plane:
                inside = clip(inside, plane, other)
                if not inside:
                    break
        if area(inside):
            yield plane, inside


def recover_planes(replay, max_issues, max_loads, polygon):
    """Recover a finite affine maximum by checking cell vertices.

    The coefficients are integer. At a rational point with denominator
    d, add less than 1/(d*(1+max_slope)) on one axis to choose the
    active plane with the greatest slope on that axis. Break remaining
    ties on the other axis using the new common denominator.
    """
    assert max_issues > 0 and max_loads >= 0 and area(polygon) > 0

    def support(point, value):
        x, y = point
        x_step = Fraction(1, lcm(x.denominator, y.denominator) * (max_issues + 1))
        xp = x + x_step
        shifted = replay((xp, y))
        y_step = Fraction(1, lcm(xp.denominator, y.denominator) * (max_loads + 1))
        issues = (shifted - value) / x_step
        loads = (replay((xp, y + y_step)) - shifted) / y_step
        constant = value - issues * x - loads * y
        assert issues.denominator == loads.denominator == constant.denominator == 1
        assert 0 <= issues <= max_issues and 0 <= loads <= max_loads
        return Plane(int(constant), int(issues), int(loads))

    start = polygon[0]
    planes = {support(start, replay(start))}
    while True:
        candidates = set()
        for plane, cell in regions(planes, polygon):
            for point in cell:
                value = replay(point)
                assert value >= plane(point)
                if value > plane(point):
                    candidates.add(support(point, value))
        if not candidates:
            return tuple(sorted(planes, key=lambda plane: (plane.issues, plane.loads, plane.constant)))
        assert planes.isdisjoint(candidates)
        planes.update(candidates)


def compare_planes(direct, winograd, polygon):
    """Partition a parameter box by which fixed schedule completes first."""
    for (a, cell), b in product(regions(direct, polygon), winograd):
        for other in winograd:
            cell = clip(cell, b, other)
        if not area(cell):
            continue
        if a == b:
            yield "tie", cell
        else:
            for winner, upper, lower in (("direct", b, a), ("winograd", a, b)):
                preferred = clip(cell, upper, lower)
                if area(preferred):
                    yield winner, preferred
