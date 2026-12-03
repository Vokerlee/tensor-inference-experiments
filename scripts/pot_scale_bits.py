"""Contained symmetric INT8/POT scale selection from FP32 exponent fields.

For normal positive maxima, the mantissa threshold is 127/64 within its binade.
No division, logarithm or FP64 operation is used by this reference decoder.
Unsupported scale domains are flagged, not silently clipped.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ScaleObservation:
    step: np.ndarray
    exponent: np.ndarray
    active: np.ndarray
    valid: np.ndarray

    def proxy(self):
        exponent = 2 * self.exponent - 2
        valid = self.valid & (~self.active | ((exponent >= -126) & (exponent <= 127)))
        safe = np.where(valid & self.active, exponent, 0)
        values = np.where(
            self.active, np.ldexp(np.ones_like(self.step), safe), np.float32(0)
        )
        return np.where(valid, values, np.float32(0)), valid


def contained(maximum):
    value = np.asarray(maximum)
    if value.dtype != np.float32 or value.size < 1:
        raise ValueError("nonempty FP32 group maxima required")
    bits = value.view(np.uint32)
    field = ((bits >> 23) & 255).astype(np.int32)
    mantissa = bits & 0x7FFFFF
    active = value > 0
    exponent = field - 127 - 6 + (mantissa > 0x7E0000).astype(np.int32)
    valid = (
        np.isfinite(value)
        & (value >= 0)
        & (~active | ((field > 0) & (exponent >= -126) & (exponent <= 127)))
    )
    exponent = np.where(active, exponent, 0)
    safe = np.where(valid, exponent, 0)
    step = np.ldexp(np.ones(value.shape, dtype=np.float32), safe)
    return ScaleObservation(step, exponent, active, valid)
