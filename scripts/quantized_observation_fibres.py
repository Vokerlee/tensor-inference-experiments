"""Compile an exact constant mode/data query for an ideal odd-q quantizer.

This is a numerical observation model, not a physical quantization kernel.
Intervals, input retention and recovery are supplied and paid by the caller.
"""

from dataclasses import dataclass
from fractions import Fraction as F

from word_interval_envelopes import covering, power


@dataclass(frozen=True)
class Encoding:
    header: int | None
    decoded: tuple
    error: F


@dataclass(frozen=True)
class ConstantResult:
    constant: bool
    header: int | None = None
    decoded: tuple | None = None
    error: F | None = None
    reason: str = "constant"


@dataclass(frozen=True)
class JointResult:
    certified: bool
    mode: str | None = None
    decoded: tuple | None = None
    header: int | None = None
    reason: str = "constant"


def encode(values, positive, negative=None):
    """Literal ideal encoding; even/asymmetric bounds support boundary controls."""
    negative = positive if negative is None else negative
    if any(type(bound) is not int or bound <= 0 for bound in (positive, negative)):
        raise ValueError("Positive integer code bounds are required")
    values = tuple(map(F, values))
    if not values:
        raise ValueError("A nonempty source vector is required")
    ratio = max(value / positive if value >= 0 else -value / negative for value in values)
    if ratio == 0:
        return Encoding(None, values, F(0))
    header = covering(ratio, 1)
    step = power(header)
    decoded = tuple(round(value / step) * step for value in values)
    return Encoding(header, decoded, max(abs(value - result) for value, result in zip(values, decoded, strict=True)))


def normalise(intervals, bound):
    if type(bound) is not int or bound < 1 or bound % 2 == 0:
        raise ValueError("The complete fibre certificate requires an odd positive bound")
    box = tuple((F(left), F(right)) for left, right in intervals)
    if not box or any(left > right for left, right in box):
        raise ValueError("Nonempty ordered intervals are required")
    return box


def _constant_box(box, bound):
    maximum = max(max(abs(left), abs(right)) for left, right in box)
    minimum = max(F(0) if left <= 0 <= right else min(abs(left), abs(right)) for left, right in box)
    if maximum == 0:
        return ConstantResult(True, None, (F(0),) * len(box), F(0))
    if minimum == 0 or covering(minimum, bound) != covering(maximum, bound):
        return ConstantResult(False, reason="variable-header")
    header = covering(maximum, bound)
    step = power(header)
    decoded = []
    error = F(0)
    for left, right in box:
        low_code, high_code = round(left / step), round(right / step)
        if low_code != high_code:
            return ConstantResult(False, reason="variable-decoded-data")
        value = low_code * step
        decoded.append(value)
        error = max(error, abs(left - value), abs(right - value))
    return ConstantResult(True, header, tuple(decoded), error)


def constant_box(intervals, bound):
    """Complete real-box decoded-constancy test under the declared odd-q model."""
    return _constant_box(normalise(intervals, bound), bound)


def joint_certificate(intervals, bound, tolerance):
    """Certify a constant (first low-or-identity mode, decoded data) observation.

    Hidden EMA/RNG state or raw-tensor fanout is not covered. The function does
    not call a general worst-error observer or any matrix multiplication.
    """
    box = normalise(intervals, bound)
    tolerance = F(tolerance)
    if tolerance < 0:
        raise ValueError("A nonnegative error budget is required")
    if all(left == right for left, right in box):
        values = tuple(left for left, _ in box)
        result = encode(values, bound)
        if result.error <= tolerance:
            return JointResult(True, "low", result.decoded, result.header)
        return JointResult(True, "exact", values, None)
    result = _constant_box(box, bound)
    if not result.constant:
        return JointResult(False, reason=result.reason)
    if result.error > tolerance:
        return JointResult(False, reason="error-budget")
    return JointResult(True, "low", result.decoded, result.header)
