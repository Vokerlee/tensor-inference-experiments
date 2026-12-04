"""Exact signed-INT24 admission on a caller-proposed binary grid.

This is a numerical oracle, not synthesized hardware. Admission uses FP32
bit fields, bounded shifts and masks, without floating-point multiplication
or a matrix operation. Rejects preserve their original FP32 representation
in the caller. A proposed grid is not a calibration or a quality certificate.
"""

import numpy as np


def grid_exponents(exponents, vectors):
    values = np.asarray(exponents)
    if values.shape != (vectors,) or values.dtype.kind not in "iu":
        raise ValueError("one integer grid exponent per vector required")
    if np.any(values < -32768) or np.any(values > 32767):
        raise ValueError("grid exponents must fit signed INT16")
    return values.astype(np.int32)


def lattice_integers(values, exponents):
    """Return candidate integers and per-value exact-admission flags.

    Only flagged values satisfy original_bits == FP32(q * 2**ell), with q
    in [-2**23, 2**23-1]. Negative zero and all nonfinite bit patterns reject.
    Integers at rejected positions are unspecified and must not be encoded.
    """
    values = np.asarray(values)
    if values.ndim != 2 or values.dtype != np.float32:
        raise ValueError("a two-dimensional native FP32 array required")
    ell = grid_exponents(exponents, len(values))[:, None]
    bits = np.ascontiguousarray(values).view(np.uint32)
    sign = bits >> np.uint32(31)
    exponent = (bits >> np.uint32(23)) & np.uint32(255)
    fraction = bits & np.uint32(0x7FFFFF)
    significand = np.where(exponent == 0, fraction, fraction | 0x800000).astype(
        np.uint64
    )
    local_exponent = np.where(exponent == 0, -149, exponent.astype(np.int32) - 150)
    shift = local_exponent - ell
    left = np.clip(shift, 0, 23).astype(np.uint64)
    right = np.clip(-shift, 0, 24).astype(np.uint64)
    magnitude = np.where(shift >= 0, significand << left, significand >> right)
    discarded = significand & ((np.uint64(1) << right) - np.uint64(1))
    exact = np.where(shift >= 0, shift <= 23, (shift >= -24) & (discarded == 0))
    zero = (bits & np.uint32(0x7FFFFFFF)) == 0
    # +0 is exactly on every proposed grid, including extreme INT16 exponents.
    magnitude = np.where(zero, np.uint64(0), magnitude)
    exact = (exact | zero) & (exponent != 255) & (bits != 0x80000000)
    bound = np.where(sign != 0, np.uint64(1 << 23), np.uint64((1 << 23) - 1))
    exact &= magnitude <= bound
    signed = magnitude.astype(np.int64) * np.where(sign == 0, 1, -1)
    return signed.astype(np.int32), exact


def restore_integers(values, exponents):
    """Decode exact INT24 values, rejecting invalid or rounded representations.

    INT24 to FP32 conversion is exact. Scaling is a scalar binary exponent
    operation. Roundtrip checking here is decoder input validation, not a
    proposed duplicated hardware admission circuit.
    """
    values = np.asarray(values)
    if values.ndim != 2 or values.dtype != np.int32:
        raise ValueError("a two-dimensional INT32 array required")
    ell = grid_exponents(exponents, len(values))
    if np.any(values < -(1 << 23)) or np.any(values >= (1 << 23)):
        raise ValueError("signed INT24 values required")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        restored = np.ldexp(values.astype(np.float32), ell[:, None])
    actual, valid = lattice_integers(restored, ell)
    if not valid.all() or not np.array_equal(actual, values):
        raise ValueError("integer/grid pair is not an exact finite FP32 value")
    return restored
