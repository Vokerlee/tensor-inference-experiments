"""Integer reference for a proposed BF16 producer-cell statistic packet.

Each cell has 128 finite BF16 values and existing symmetric POT INT8 codes.
The 16-bit packet contains a signed exponent (9), code-energy logarithm (5),
and source quantization squared-error upper bucket (2). This is a proposed
format, not a standardized microscaling header or a synthesized circuit.
"""

from dataclasses import dataclass

import numpy as np


CELL = 128
ZERO = 31
ERROR_NUMERATORS = (0, 2 * CELL, 3 * CELL, 4 * CELL)  # denominator 16


@dataclass(frozen=True)
class CellStatistics:
    packets: np.ndarray
    code_energy: np.ndarray
    residual_q8_squared_upper: np.ndarray


def fields(packets):
    """Decode and validate packets; zero means zero *codes*, not an error flag."""
    if packets.dtype != np.uint16:
        raise ValueError("UINT16 packets required")
    exponent = (packets & 511).astype(np.int32)
    exponent = np.where(exponent >= 256, exponent - 512, exponent)
    logarithm = ((packets >> 9) & 31).astype(np.int32)
    bucket = (packets >> 14).astype(np.int32)
    if np.any((exponent < -139) | (exponent > 122)) or np.any(
        (logarithm > 20) & (logarithm != ZERO)
    ):
        raise ValueError("packet outside the finite-BF16 producer domain")
    return exponent, logarithm, bucket


def pack(exponents, logarithms, buckets):
    """No exponent truncation or silent use of reserved energy fields."""
    arrays = (exponents, logarithms, buckets)
    if any(a.dtype != np.int32 for a in arrays) or not (
        exponents.shape == logarithms.shape == buckets.shape
    ):
        raise ValueError("same-shaped INT32 packet fields required")
    if np.any((buckets < 0) | (buckets > 3)) or np.any(logarithms < 0):
        raise ValueError("invalid statistic field")
    if np.any((exponents < -139) | (exponents > 122)) or np.any(
        (logarithms > 20) & (logarithms != ZERO)
    ):
        raise ValueError("packet outside the finite-BF16 producer domain")
    return ((exponents & 511) | (logarithms << 9) | (buckets << 14)).astype(np.uint16)


def statistics(values, codes, exponents):
    """Verify source codes and compute header taps using BF16 bit fields.

    There are no floating-point residual squares. If x / 2**e has a fractional
    residual d after RNE, r = ceil(256 * abs(d)) is obtained with shifts and
    sticky-bit tests. Sum(r*r)/65536 bounds the cell's scaled squared error.
    The vectorized arrays here are offline reference storage, not a pipeline.
    """
    if (
        values.dtype != np.float32
        or codes.dtype != np.int8
        or exponents.dtype != np.int32
        or values.shape != codes.shape
        or values.ndim < 2
        or values.shape[-1] != CELL
        or exponents.shape != values.shape[:-1]
        or not np.isfinite(values).all()
        or np.any(values.view(np.uint32) & 65535)
        or np.any(codes == -128)
        or np.any((exponents < -139) | (exponents > 122))
    ):
        raise ValueError(
            "finite BF16 cells, symmetric INT8 codes and BF16 exponents required"
        )
    word = values.view(np.uint32) >> 16
    field = ((word >> 7) & 255).astype(np.int32)
    mantissa = ((word & 127) | np.where(field != 0, 128, 0)).astype(np.int64)
    power = np.where(field != 0, field - 134, -133)
    shift = power - exponents[..., None]
    # A containing POT scale permits at most six left shifts for BF16 subnormals.
    if np.any((mantissa != 0) & (shift > 6)):
        raise ValueError("exponent does not contain the source cell")
    right = (-shift).clip(0, 30)
    divisor = np.left_shift(np.int64(1), right)
    quotient, remainder = mantissa // divisor, mantissa % divisor
    increment = (2 * remainder > divisor) | (
        (2 * remainder == divisor) & (quotient % 2 == 1)
    )
    rounded = np.where(
        shift >= 0,
        np.left_shift(mantissa, shift.clip(0, 6)),
        quotient + increment,
    )
    signed = np.where(word >> 15, -rounded, rounded)
    if np.any(rounded > 127) or not np.array_equal(signed, codes.astype(np.int64)):
        raise ValueError(
            "codes are not containing-scale BF16 nearest-even quantization"
        )
    # For right shifts <=8 the residual Q0.8 magnitude is already integral.
    small = (-shift).clip(0, 8)
    residual = np.abs(mantissa - (rounded << small)) << (8 - small)
    # For larger shifts rounded=0: ceil(m / 2**(s-8)); s>=16 gives 0 or 1.
    extra = (-shift - 8).clip(0, 8)
    denominator = np.left_shift(np.int64(1), extra)
    tiny = (mantissa + denominator - 1) // denominator
    residual = np.where(shift >= 0, 0, np.where(shift >= -8, residual, tiny))
    if np.any(residual > 128):
        raise AssertionError("nearest-even residual exceeded half a scale unit")
    energy = np.sum(codes.astype(np.int64) ** 2, axis=-1)
    error = np.sum(residual**2, axis=-1)
    logarithm = np.zeros(energy.shape, np.int32)
    for bit in range(21):
        logarithm = np.where(energy >= (1 << bit), bit, logarithm)
    logarithm = np.where(energy != 0, logarithm, ZERO).astype(np.int32)
    bucket = np.where(
        error == 0,
        0,
        np.where(error <= CELL * 8192, 1, np.where(error <= CELL * 12288, 2, 3)),
    ).astype(np.int32)
    # This producer chooses the smallest *containing* scale. Validate that
    # stronger domain; it justifies the exponent-only norm lower control.
    maximum = np.max(np.abs(values.astype(np.float64)), axis=-1)
    scale = np.ldexp(np.ones(exponents.shape, np.float64), exponents)
    live = maximum > 0
    if np.any(maximum > 127 * scale) or np.any(live & (maximum <= 127 * scale / 2)):
        raise ValueError("exponent is not the smallest containing scale")
    if np.any(live & (energy < 64**2)) or np.any((energy == 0) != ~live):
        raise AssertionError("nonzero BF16 source must have a code of magnitude >=64")
    return CellStatistics(pack(exponents, logarithm, bucket), energy, error)
