"""Exact local worst-error model for independent full binary source intervals.

Source values have gradual subnormals. The quantizer itself has ideal unbounded
dyadic scales and real reconstruction; this is not a native quantizer kernel.
"""

from dataclasses import dataclass
from fractions import Fraction as F


def power(exponent):
    return F(1 << exponent) if exponent >= 0 else F(1, 1 << -exponent)


def ceiling(value):
    return -(-value.numerator // value.denominator)


def covering(magnitude, bound):
    ratio = magnitude / bound
    exponent = ratio.numerator.bit_length() - ratio.denominator.bit_length()
    return exponent + (power(exponent) < ratio)


@dataclass(frozen=True)
class SourceFormat:
    precision: int
    minimum: int
    maximum: int

    def __post_init__(self):
        if self.precision < 2 or self.minimum > self.maximum:
            raise ValueError("Invalid finite source format")

    @property
    def quantum(self):
        return power(self.minimum - self.precision + 1)

    @property
    def largest_units(self):
        return ((1 << self.precision) - 1) << (self.maximum - self.minimum)

    def contains(self, value):
        units = abs(F(value)) / self.quantum
        if units.denominator != 1 or units > self.largest_units:
            return False
        integer = units.numerator
        shift = max(0, integer.bit_length() - self.precision)
        return integer % (1 << shift) == 0

    def _positive(self, value, upward):
        units = F(value) / self.quantum
        integer = ceiling(units) if upward else units.numerator // units.denominator
        shift = max(0, integer.bit_length() - self.precision)
        step = 1 << shift
        integer = ((integer + step - 1) // step if upward else integer // step) * step
        if integer > self.largest_units:
            return None if upward else self.largest_units * self.quantum
        return integer * self.quantum

    def ceil_native(self, value):
        value = F(value)
        if value >= 0:
            return self._positive(value, True)
        return -self._positive(-value, False)

    def floor_native(self, value):
        value = F(value)
        if value >= 0:
            return self._positive(value, False)
        opposite = self._positive(-value, True)
        return None if opposite is None else -opposite

    def trim(self, lower, upper):
        if lower > upper:
            raise ValueError("Reversed source interval")
        left, right = self.ceil_native(lower), self.floor_native(upper)
        if left is None or right is None or left > right:
            raise ValueError("Empty admitted source interval")
        return left, right


def distance(value, step):
    return abs(value - round(value / step) * step)


def worst_error(source, intervals, bound, *, source_relation="cartesian"):
    """Return an exact numeric envelope and a logical, not physical, work ledger.

    The caller supplies and pays for a valid Cartesian relation and native
    endpoints. The relation label is checked; independence is not inferred.
    """
    if source_relation != "cartesian":
        raise ValueError("A declared Cartesian source relation is required")
    if type(bound) is not int or bound < 1 or bound % 2 == 0:
        raise ValueError("An odd positive code bound is required")
    if source.precision < bound.bit_length() + 1:
        raise ValueError("The source needs a representable-midpoint precision margin")
    intervals = tuple((F(left), F(right)) for left, right in intervals)
    if not intervals:
        raise ValueError("At least one source interval is required")
    largest = second = F(0)
    owner = 0
    for index, (left, right) in enumerate(intervals):
        if left > right or not source.contains(left) or not source.contains(right):
            raise ValueError("Full source intervals need admitted native endpoints")
        magnitude = max(abs(left), abs(right))
        if magnitude > largest:
            second, largest, owner = largest, magnitude, index
        elif magnitude > second:
            second = magnitude
    result = dict(error=F(0), cover=None, anchor_class="zero", midpoint_queries=0,
                  endpoint_residuals=0, interval_reads=len(intervals), relation=source_relation)
    if not largest:
        return result
    exponent = covering(largest, bound)
    step = power(exponent)
    boundary = bound * step / 2
    multiple = second > boundary
    result.update(cover=exponent, anchor_class="multiple" if multiple else "unique")
    if step <= source.quantum:
        return result

    def fixed(interval):
        left, right = interval
        result["midpoint_queries"] += 1
        midpoint = (ceiling(left / step - F(1, 2)) + F(1, 2)) * step
        if midpoint <= right:
            return step / 2
        result["endpoint_residuals"] += 2
        return max(distance(left, step), distance(right, step))

    worst = F(0)
    for index, (left, right) in enumerate(intervals):
        result["interval_reads"] += 1
        if multiple or index != owner:
            worst = max(worst, fixed((left, right)))
            continue
        successor = source.ceil_native(boundary + source.quantum)
        if successor is None:
            raise ValueError("Source maximum cannot supply the claimed anchor")
        negative = (left, min(right, -successor))
        positive = (max(left, successor), right)
        for piece in (negative, positive):
            if piece[0] <= piece[1]:
                worst = max(worst, fixed(piece))
    result["error"] = worst
    return result
