"""Recover exact completion curves from replays of fixed event schedules."""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Line:
    constant: int
    issues: int

    def __call__(self, ticks):
        return self.constant + self.issues * ticks

    def crossing(self, other):
        return Fraction(self.constant - other.constant, other.issues - self.issues)


def recover(replay, max_issues, low, high):
    """Find active lines of a max over integer paths with bounded slopes.

    The replay must use the same event graph at every issue duration.
    A one-sided probe shorter than the minimum distance to any distinct
    rational breakpoint finds a supporting line. At the intersection of
    two supports, one additional replay either closes the interval or
    supplies another support. Return lines in slope order.
    """
    assert low < high and max_issues > 0

    def support(point, side, at_point):
        step = Fraction(side, point.denominator * (1 + max_issues))
        issues = (replay(point + step) - at_point) / step
        assert issues.denominator == 1 and 0 <= issues <= max_issues
        constant = at_point - issues * point
        assert constant.denominator == 1
        return Line(int(constant), int(issues))

    first = support(low, 1, replay(low))
    last = support(high, -1, replay(high))
    if first == last:
        return (first,)
    pending = [(low, high, first, last)]
    known = {first, last}
    while pending:
        left, right, a, b = pending.pop()
        assert a.issues < b.issues
        point = a.crossing(b)
        assert left < point < right
        value = replay(point)
        assert value >= a(point)
        if value > a(point):
            middle = support(point, 1, value)
            assert a.issues < middle.issues < b.issues
            known.add(middle)
            pending.extend(((left, point, a, middle), (point, right, middle, b)))
    return tuple(sorted(known, key=lambda line: line.issues))


def breakpoints(lines):
    return [a.crossing(b) for a, b in zip(lines, lines[1:])]


def completion(lines, issue_ticks):
    return max(line(issue_ticks) for line in lines)


def policy_intervals(policies, low, high):
    """Find all open intervals and points of minimum completion.

    Each policy is a convex envelope. Intersections between active
    lines determine where their lower envelope can change, including
    switches between schedules of the same matrix lowering.
    """
    vertices = {low, high}
    for _, lines in policies:
        vertices.update(breakpoints(lines))
    coarse = sorted(vertices)
    assert coarse[0] == low and coarse[-1] == high
    for a, b in zip(coarse, coarse[1:]):
        center = (a + b) / 2
        active = {max(lines, key=lambda line: line(center)) for _, lines in policies}
        for left in active:
            for right in active:
                if left.issues < right.issues:
                    cross = left.crossing(right)
                    if a < cross < b:
                        vertices.add(cross)
    points = sorted(vertices)

    def winners(ticks):
        scores = [(completion(lines, ticks), name) for name, lines in policies]
        fastest = min(score for score, _ in scores)
        return tuple(sorted(name for score, name in scores if score == fastest))

    return [(a, b, winners(a), winners((a + b) / 2)) for a, b in zip(points, points[1:])], winners(high)
