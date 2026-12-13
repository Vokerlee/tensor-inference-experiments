"""Exact REAL-box worst error for a narrow symmetric dynamic M/q quantizer.

This is an analysis service on supplied Cartesian intervals, not a runtime
observer or a native quantizer. Scales and reconstruction here are exact real
numbers. The logical candidate count does not model hardware cycles or energy.
"""

from dataclasses import dataclass
from fractions import Fraction as F


@dataclass(frozen=True)
class Envelope:
    error: F
    witness: tuple[F, ...]
    endpoint_residuals: int
    midpoint_tests: int


def _top_two(values):
    first = second = F(0)
    owner = -1
    for index, value in enumerate(values):
        if value > first:
            second, first, owner = first, value, index
        elif value > second:
            second = value
    return first, second, owner


def _distance(value, maximum, bound):
    if not maximum:
        return F(0)
    step = maximum / bound
    return abs(value - round(value / step) * step)


def worst_error(intervals, bound, *, source_relation="cartesian-real"):
    """Use at most four endpoint residuals and one midpoint test per coordinate.

    A source witness is returned, including an actual other-coordinate range
    owner. Native formats, clipping asymmetry, offsets, correlations and finite
    division/reconstruction require a separate contract and analysis.
    """
    if source_relation != "cartesian-real":
        raise ValueError("A declared Cartesian REAL box is required")
    if type(bound) is not int or bound < 1:
        raise ValueError("A positive integer narrow-symmetric code bound is required")
    intervals = tuple((F(left), F(right)) for left, right in intervals)
    if not intervals or any(left > right for left, right in intervals):
        raise ValueError("Nonempty ordered finite rational intervals are required")
    low = tuple(F(0) if left <= 0 <= right else min(abs(left), abs(right))
                for left, right in intervals)
    high = tuple(max(abs(left), abs(right)) for left, right in intervals)
    if len(intervals) == 1:
        return Envelope(F(0), (intervals[0][0],), 0, 0)
    low_first, low_second, low_owner = _top_two(low)
    high_first, high_second, high_owner = _top_two(high)
    best = F(0)
    chosen = None
    residuals = midpoint_tests = 0
    for index, (a, d) in enumerate(zip(low, high)):
        lower = max(a, low_second if index == low_owner else low_first)
        upper = high_second if index == high_owner else high_first
        if not upper or lower > upper:
            continue
        for maximum in (lower, upper):
            for value in (a, min(d, maximum)):
                residuals += 1
                error = _distance(value, maximum, bound)
                if error > best:
                    best, chosen = error, (index, maximum, value)
        midpoint_tests += 1
        target = bound * a / upper - F(1, 2)
        k = max(0, -(-target.numerator // target.denominator))
        if k >= bound:
            continue
        ratio = (k + F(1, 2)) / bound
        maximum = min(upper, d / ratio)
        if maximum >= lower and maximum / (2 * bound) > best:
            best, chosen = maximum / (2 * bound), (index, maximum, ratio * maximum)
    magnitudes = list(low)
    if chosen is not None:
        index, maximum, value = chosen
        anchor = next(j for j, upper in enumerate(high) if j != index and upper >= maximum)
        magnitudes[index], magnitudes[anchor] = value, maximum
    witness = tuple(magnitude if left <= magnitude <= right else -magnitude
                    for magnitude, (left, right) in zip(magnitudes, intervals))
    return Envelope(best, witness, residuals, midpoint_tests)


def fp32_bridge_margin(maximum):
    """Conservative HAND bound for the documented admitted FP32 pipeline only.

    Inputs must be FP32, q<=255, M/q normal, scale ceil32(RN64(M/q)),
    direct RN32 division, integer RNE and RN32 reconstruction without overflow.
    This function does not validate those semantic preconditions.
    """
    maximum = F(maximum)
    if maximum < 0:
        raise ValueError("A nonnegative maximum is required")
    return 8 * F(1, 2**24) * maximum + 2 * F(1, 2**149)
