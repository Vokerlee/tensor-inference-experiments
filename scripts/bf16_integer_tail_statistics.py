"""Integer-only upper tail-power summaries for the eleven-bit source format.

A uint16 sum uses units p²*2^-25, where p is the power of two obtained from
the existing BF16 maximum header. Mantissa rounding, a fixed square table,
directed right shifts and additions suffice. The numerical recipe is a
reference, not synthesized hardware or a novel squaring method.
"""

from functools import lru_cache

import numpy as np

from bf16_quantizer_storage import GROUP, RANK_MAX, bf16_bits

FRACTION = 25
MAX_UNITS = (GROUP - 1) * (1 << (FRACTION - 14))


@lru_cache(maxsize=8)
def square_table(mantissa_bits):
    if (
        not isinstance(mantissa_bits, int)
        or isinstance(mantissa_bits, bool)
        or not 0 <= mantissa_bits <= 7
    ):
        raise ValueError("retained mantissa bits must be an integer from zero to seven")
    step = 1 << (7 - mantissa_bits)
    table = (np.arange(256 // step + 1, dtype=np.uint32) * step) ** 2
    table.flags.writeable = False
    return table


def ceil_shift(value, right):
    """Ceil-divide unsigned words by powers of two, including very large shifts."""
    shift = np.minimum(right, 32).astype(np.uint64)
    word = value.astype(np.uint64)
    return ((word + (np.uint64(1) << shift) - 1) >> shift).astype(np.uint32)


def encode(values, *, mantissa_bits=3):
    table = square_table(mantissa_bits)
    raw = bf16_bits(values).reshape(len(values), -1, GROUP)
    magnitude = raw & 32767
    maximum = magnitude.max(-1)
    cutoff = np.maximum(maximum.astype(np.int32) - RANK_MAX, 0)
    exponent = (magnitude >> 7).astype(np.int32)
    reference = np.maximum((maximum >> 7).astype(np.int32), 1)
    mantissa = (magnitude & 127).astype(np.uint32) + np.where(exponent > 0, 128, 0)
    step = 1 << (7 - mantissa_bits)
    index = ((mantissa + step - 1) // step).astype(np.int32)
    square = table[index]
    right = 2 * (reference[..., None] - np.maximum(exponent, 1)) + 14 - FRACTION
    active = (magnitude <= cutoff[..., None]) & (mantissa > 0)
    if np.any(active & (right < 3)):
        raise ValueError("discarded BF16 tail exceeds the declared normalized range")
    units = np.where(active, ceil_shift(square, np.maximum(right, 0)), 0)
    total = units.sum(-1, dtype=np.uint32)
    if np.any(total > MAX_UNITS):
        raise ValueError("tail statistic exceeds the proved uint16 range")
    return total.astype(np.uint16)


def validate(units, maxima):
    if (
        units.dtype != np.uint16
        or maxima.dtype != np.uint16
        or units.ndim != 2
        or units.shape != maxima.shape
        or min(units.shape) < 1
        or np.any(maxima >= 0x7F80)
        or np.any(units > MAX_UNITS)
    ):
        raise ValueError(
            "matching uint16 tail units and finite BF16 maximum headers required"
        )


def scaled_value(units, reference):
    """Exact binary64 decoding for audits, not a deployed FP32 conversion.

    uint32 units and finite BF16 exponent ranges fit binary64 exactly. A later
    FP32 controller still needs an explicit conversion/domain contract.
    """
    return np.ldexp(
        units.astype(np.float64),
        2 * (reference.astype(np.int32) - 127) - FRACTION,
    )


def decode(units, maxima):
    validate(units, maxima)
    reference = np.maximum(maxima >> 7, 1)
    return scaled_value(units, reference)


def combine(units, maxima, *, cells=8):
    """Combine whole cells using directed integer exponent alignment.

    Returns uint32 group sums and uint8 reference exponents. No floating-point
    arithmetic is needed for combination. Directed shifts add conservatism;
    cell fragments or unsupported group geometry must use another contract.
    """
    validate(units, maxima)
    if (
        not isinstance(cells, int)
        or isinstance(cells, bool)
        or not 1 <= cells <= 65536
        or units.shape[-1] % cells
    ):
        raise ValueError("supported whole-cell receiving geometry required")
    shape = (units.shape[0], units.shape[1] // cells, cells)
    reference = np.maximum(maxima.reshape(shape) >> 7, 1).astype(np.int32)
    group_reference = reference.max(-1)
    shifts = 2 * (group_reference[..., None] - reference)
    aligned = ceil_shift(units.reshape(shape), shifts)
    total = aligned.sum(-1, dtype=np.uint64)
    if np.any(total > np.iinfo(np.uint32).max):
        raise ValueError("combined tail statistic exceeds uint32")
    return total.astype(np.uint32), group_reference.astype(np.uint8)
