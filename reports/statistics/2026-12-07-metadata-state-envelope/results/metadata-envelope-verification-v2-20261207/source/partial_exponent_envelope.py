"""Next-update bounds from already-encoded FP16 exponent fields.

This is standard exponent range accounting. The reduction happens AFTER the
current state is encoded; its result can only select a LATER update's scale.
It does not select the current exponent or establish free header commit timing.
Two I16 fields (storage scale and this bound exponent) occupy four logical bytes
per N128 row. The minimum I16 value is the all-zero sentinel.
"""

import numpy as np

ZERO = np.int16(-32768)


def encode(stored):
    if (
        stored.payload.dtype != np.float16
        or stored.payload.ndim != 2
        or not 1 <= stored.payload.shape[0] <= 256
        or stored.payload.shape[1] != 128
        or stored.exponents is None
        or stored.exponents.dtype != np.int16
        or stored.exponents.shape != (len(stored.payload),)
    ):
        raise ValueError("scaled FP16 N128 rows with I16 storage exponents required")
    magnitude = stored.payload.view(np.uint16) & 0x7FFF
    exponent = np.max(magnitude >> 10, axis=-1)
    if np.any(exponent == 31):
        raise ValueError("nonfinite FP16 payload")
    nonzero = np.bitwise_or.reduce(magnitude, axis=-1) != 0
    result = stored.exponents.astype(np.int32) + exponent.astype(np.int32) - 14
    if np.any(nonzero & ((result <= int(ZERO)) | (result > 32767))):
        raise OverflowError("bound exponent not representable")
    return np.where(nonzero, result, ZERO).astype(np.int16)


def decode(exponents):
    if exponents.dtype != np.int16 or exponents.ndim != 1:
        raise ValueError("I16 bound-exponent rows required")
    zero = exponents == ZERO
    safe = np.where(zero, 0, exponents).astype(np.int32)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        bound = np.ldexp(np.ones(len(safe), np.float32), safe)
    bound[zero] = 0
    if not np.isfinite(bound).all():
        raise OverflowError("stored exponent envelope is not finite; no raw escape")
    return bound
