"""Candidate critical-grid source pruning for worst monotone failure queries.

Intervals, source format and query type are supplied, paid information.
Representatives do not preserve decoded tensors or arbitrary controller traces.
"""

from dataclasses import dataclass
from fractions import Fraction as F

from word_interval_envelopes import ceiling, covering, distance, power


@dataclass(frozen=True)
class Peak:
    lower: F
    upper: F
    exponent: int
    point: F
    error: F


class Acquisition:
    """Record every fixed-grid query; this is a logical acquisition ledger."""

    def __init__(self, source):
        self.source = source
        self.queries = []
        self.search_comparisons = 0

    def peak(self, lower, upper, exponent):
        if lower < 0 or lower > upper or not all(self.source.contains(x) for x in (lower, upper)):
            raise ValueError("An ordered nonnegative native interval is required")
        step = power(exponent)
        point = lower
        if step <= self.source.quantum:
            error = F(0)
        else:
            midpoint = (ceiling(lower / step - F(1, 2)) + F(1, 2)) * step
            if midpoint <= upper and self.source.contains(midpoint):
                point, error = midpoint, step / 2
            else:
                left, right = distance(lower, step), distance(upper, step)
                point, error = (upper, right) if right > left else (lower, left)
        result = Peak(lower, upper, exponent, point, error)
        self.queries.append(result)
        return result

    def first(self, lower, upper, tolerance, critical):
        if upper <= tolerance:
            return lower, None
        left, right = critical, covering(2 * upper, 1)
        if left > right:
            raise AssertionError("A native failing witness cannot precede the critical grid")
        initial_span = right - left + 1
        comparisons = 0
        while left < right:
            middle = (left + right) // 2
            peak = self.peak(lower, upper, middle)
            if peak.error > tolerance:
                right = middle
            else:
                left = middle + 1
            comparisons += 1
        self.search_comparisons += comparisons
        if comparisons > (initial_span - 1).bit_length():
            raise AssertionError("First-failure search exceeded its logarithmic cap")
        peak = self.peak(lower, upper, left)
        if peak.error <= tolerance:
            raise AssertionError("The final grid must have an admitted failing witness")
        return peak.point, left


def critical_grid(source, tolerance):
    critical = source.minimum - source.precision + 2
    if tolerance:
        candidate = covering(2 * tolerance, 1)
        candidate += power(candidate - 1) <= tolerance
        critical = max(critical, candidate)
    return critical


def reduce_interval(source, lower, upper, bound, tolerance, *, relation="full-word-interval"):
    if relation != "full-word-interval":
        raise ValueError("Full source-word intervals are required")
    if type(bound) is not int or bound < 1 or bound % 2 == 0:
        raise ValueError("An odd positive code bound is required")
    if source.precision < bound.bit_length() + 1:
        raise ValueError("The source needs a representable-midpoint precision margin")
    lower, upper, tolerance = F(lower), F(upper), F(tolerance)
    if tolerance < 0 or lower > upper or not all(source.contains(x) for x in (lower, upper)):
        raise ValueError("Ordered admitted endpoints and a nonnegative tolerance are required")
    minimum = F(0) if lower <= 0 <= upper else min(abs(lower), abs(upper))
    maximum = max(abs(lower), abs(upper))
    critical = critical_grid(source, tolerance)
    acquisition = Acquisition(source)
    cover = covering(maximum, bound) if maximum else None

    def lift(value):
        return value if lower <= value <= upper else -value

    def record(value, failure):
        point = lift(value)
        exponent = covering(value, bound) if value else None
        return dict(point=point, cover=exponent,
                    effective_cover=exponent if exponent is not None and exponent >= critical else None,
                    failure=failure)

    if not maximum:
        representatives = [record(F(0), None)]
        kind = "zero"
    else:
        step = power(cover)
        poison = None
        if step > source.quantum:
            successor = source.ceil_native(bound * step / 2 + source.quantum)
            if successor is None:
                raise AssertionError("An admitted maximum must provide a coarsest-cover successor")
            peak = acquisition.peak(max(minimum, successor), maximum, cover)
            if peak.error > tolerance:
                poison = peak.point
        if poison is not None:
            _, failure = acquisition.first(poison, poison, tolerance, critical)
            representatives, kind = [record(poison, failure)], "poison"
        else:
            kind = "safe"
            if cover > critical and (minimum == 0 or covering(minimum, bound) != cover):
                raise AssertionError("A scalar-safe interval cannot cross a cover above the critical grid")
            parts = [(minimum, maximum)]
            if cover == critical:
                boundary = bound * power(critical - 1)
                successor = source.ceil_native(boundary + source.quantum)
                if successor is None:
                    raise AssertionError("A critical cover needs its admitted upper part")
                parts = [(minimum, min(maximum, boundary)), (max(minimum, successor), maximum)]
            representatives = []
            for left, right in parts:
                if left <= right:
                    point, failure = acquisition.first(left, right, tolerance, critical)
                    representatives.append(record(point, failure))
    if not 1 <= len(representatives) <= 2:
        raise AssertionError("The candidate construction must retain one or two points")
    return dict(kind=kind, critical=critical, cover=cover, representatives=representatives,
                queries=acquisition.queries, search_comparisons=acquisition.search_comparisons)
