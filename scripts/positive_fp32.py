"""Directed FP32 bounds for nonnegative scalar/vector research calculations.

Each upward operation encloses its exact real positive result under ordinary
FP32 nearest rounding plus nextafter. Unsupported normal-domain/overflow cases
carry valid=False. This reference is not a target-device instruction model.
"""

from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np


TINY = np.finfo(np.float32).tiny


def normal_or_zero(value):
    return np.isfinite(value) & ((value == 0) | (value >= TINY))


@dataclass(frozen=True)
class Upper:
    value: np.ndarray
    valid: np.ndarray

    @classmethod
    def exact(cls, value):
        data = np.asarray(value)
        if data.dtype != np.float32:
            raise ValueError(
                "exact FP32 input required; prepare other metadata separately"
            )
        valid = normal_or_zero(data)
        return cls(np.where(valid, data, np.float32(0)), valid)

    @classmethod
    def metadata(cls, value):
        """Offline upward conversion of supplied nonnegative FP64 metadata."""
        data = np.asarray(value)
        if data.dtype != np.float64:
            raise ValueError("FP64 static metadata required")
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            nearest = data.astype(np.float32)
            above = np.nextafter(nearest, np.float32(np.inf))
        upper = np.where(nearest.astype(np.float64) < data, above, nearest)
        valid = np.isfinite(data) & (data >= 0) & normal_or_zero(upper)
        return cls(np.where(valid, upper, np.float32(0)), valid)

    def _combine(self, other, *, multiply):
        if not isinstance(other, Upper):
            raise TypeError("positive bound operations need explicit Upper operands")
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            result = (
                np.multiply(self.value, other.value, dtype=np.float32)
                if multiply
                else np.add(self.value, other.value, dtype=np.float32)
            )
            active = (
                (self.value > 0) & (other.value > 0)
                if multiply
                else (self.value > 0) | (other.value > 0)
            )
            upper = np.where(
                active, np.nextafter(result, np.float32(np.inf)), np.float32(0)
            )
        valid = (
            self.valid & other.valid & np.isfinite(upper) & (~active | (result >= TINY))
        )
        return Upper(np.where(valid, upper, np.float32(0)), valid)

    def add(self, other):
        return self._combine(other, multiply=False)

    def multiply(self, other):
        return self._combine(other, multiply=True)

    def sum(self, axis):
        values = np.moveaxis(self.value, axis, 0)
        flags = np.moveaxis(self.valid, axis, 0)
        if len(values) < 1:
            raise ValueError("nonempty positive reduction required")
        total = Upper.exact(np.zeros(values.shape[1:], dtype=np.float32))
        for value, valid in zip(values, flags, strict=True):
            total = total.add(Upper(value, valid))
        return total

    def maximum(self, axis):
        if self.value.shape[axis] < 1:
            raise ValueError("nonempty maximum required")
        return Upper(self.value.max(axis=axis), self.valid.all(axis=axis))

    def at(self, key):
        return Upper(self.value[key], self.valid[key])


def downward_budget(tolerance, lower_norm):
    """Downward evaluation of tau²*S for a supplied FP32 lower norm.

    The tolerance's exact Python-float value is the contract. Its square is
    prepared once using rational arithmetic; no rational operations are needed
    for a row in a hardware implementation. Invalid outputs have valid=False.
    """
    if (
        not isinstance(tolerance, (float, int))
        or isinstance(tolerance, bool)
        or not math.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("finite nonnegative tolerance required")
    lower = np.asarray(lower_norm)
    if lower.dtype != np.float32:
        raise ValueError("FP32 lower norm required")
    exact = Fraction(float(tolerance)) ** 2
    if exact > Fraction(float(np.finfo(np.float32).max)):
        return np.zeros_like(lower), np.zeros(lower.shape, dtype=bool)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        coefficient = np.float32(float(exact))
        if coefficient > 0:
            coefficient = np.nextafter(coefficient, np.float32(0))
        result = np.multiply(lower, coefficient, dtype=np.float32)
        downward = np.nextafter(result, np.float32(0))
    valid = (
        normal_or_zero(lower)
        & np.isfinite(coefficient)
        & ((tolerance == 0) | (coefficient >= TINY))
        & np.isfinite(result)
    )
    return np.where(valid, downward, np.float32(0)), valid
