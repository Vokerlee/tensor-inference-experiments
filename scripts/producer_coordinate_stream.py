"""Bounded integer F2 coordinate rows from an existing pixel128 producer grid.

Current-row common-grid reconciliation and exact trailing-zero normalization
reuse established operations. Input windows are caller-owned views; gathering,
physical banks and output rate are not proved by this arithmetic reference.
"""

from dataclasses import dataclass

import numpy as np

from raw_winograd_column_cache import HORIZONTAL, VERTICAL


@dataclass(frozen=True)
class Headers:
    common_exponents: np.ndarray
    live_channels: int
    source_values_examined: int
    source_scale_cells_examined: int


@dataclass(frozen=True)
class CoordinateRow:
    window: int
    low: np.ndarray
    high: np.ndarray
    exponent: np.int16
    presence: int
    transform_scratch_bytes: int
    digit_buffer_bytes: int


def validate(codes, exponents, channels):
    """Offline domain checks, not observations used to predict later rows."""
    if (
        codes.dtype != np.int8
        or codes.ndim != 4
        or codes.shape[0] < 1
        or codes.shape[1] not in (128, 256)
        or codes.shape[-2:] != (4, 4)
        or type(channels) is not int
        or not 1 <= channels <= codes.shape[1]
        or exponents.dtype != np.int32
        or exponents.shape != (len(codes), codes.shape[1] // 128, 4, 4)
        or exponents.min(initial=0) < -1000
        or exponents.max(initial=0) > 1000
        or (codes == -128).any()
        or (codes[:, channels:] != 0).any()
    ):
        raise ValueError(
            "symmetric pixel128 I8 windows, bounded I32 headers and zero padding required"
        )


def prepare_headers(codes, exponents, *, channels):
    """One cached I16 common exponent per current window and K group.

    Source codes identify empty producer cells. No free zero flag in the old
    header is assumed: charge a full16*K live-value scan plus16*ceil(K/128)
    exponent cells per window. These headers remain valid only while input
    codes/exponents remain unchanged. Producer zero-sentinel variants are separate.
    """
    validate(codes, exponents, channels)
    headers = np.empty(len(codes), np.int16)
    for row in range(len(codes)):
        minimum, maximum = 10000, -10000
        for first in range(0, channels, 128):
            for i in range(4):
                for j in range(4):
                    if np.any(codes[row, first : min(first + 128, channels), i, j]):
                        exponent = int(exponents[row, first // 128, i, j])
                        minimum, maximum = min(minimum, exponent), max(
                            maximum, exponent
                        )
        headers[row] = max(minimum, maximum - 6) if maximum != -10000 else 0
    headers.flags.writeable = False
    return Headers(
        headers,
        channels,
        16 * len(codes) * channels,
        16 * len(codes) * ((channels + 127) // 128),
    )


def align(value, exponent, common):
    """Signed integer ties-to-even rescaling; no wide vector temporary."""
    shift = common - exponent
    value = int(value)
    if not value:
        return 0
    if shift <= 0:
        if shift < -6:
            raise ValueError("common exponent violates six-bit left-shift headroom")
        return value << -shift
    if shift >= 8:
        return 0
    denominator = 1 << shift
    quotient, remainder = divmod(abs(value), denominator)
    increment = 2 * remainder > denominator or (
        2 * remainder == denominator and quotient & 1
    )
    rounded = quotient + increment
    return -rounded if value < 0 else rounded


def normalize_digits(values, common, digits):
    """Reuse exact common trailing zeros and balanced signed radix256 digits.

    Caller owns bounded I16 values and reusable two-row I8 storage. The OR,
    CTZ and split are the same deployed work for streaming or retained columns.
    """
    bits = 0
    for value in values:
        bits |= abs(int(value))
    shift = (bits & -bits).bit_length() - 1 if bits else 0
    presence = 0
    for k, original in enumerate(values):
        value = int(original) >> shift
        high = (value + 128) // 256
        low = value - 256 * high
        assert -128 <= low <= 127 and -128 <= high <= 127
        digits[:, k] = low, high
        presence |= int(low != 0) | (int(high != 0) << 1)
    return np.int16(common + shift if bits else 0), presence


def coordinate_rows(codes, exponents, headers, coordinate, column):
    """Emit borrowed low/high I8 rows under one fixed prepared weight context.

    Two live-K I16 vectors and two live-K I8 vectors are reused. The caller-owned
    common-header table costs2*M bytes, independently of the2*M exponent FIFO
    and two-bit-per-row return masks a downstream implementation may require.
    Consume both read-only views before advancing; zeros in inactive K256 lanes
    must be supplied by the backend. No M-row digit/product cache is allocated.
    """
    channels = headers.live_channels
    validate(codes, exponents, channels)
    if (
        type(coordinate) is not int
        or coordinate not in range(4)
        or type(column) is not int
        or column not in range(4)
        or headers.common_exponents.dtype != np.int16
        or headers.common_exponents.shape != (len(codes),)
    ):
        raise ValueError(
            "coordinate/column0..3 and one common I16 exponent per window required"
        )
    scratch = np.empty((2, channels), np.int16)
    digits = np.empty((2, channels), np.int8)
    borrowed = digits.view()
    borrowed.flags.writeable = False
    c0, c1, plus = HORIZONTAL[column]
    r0, r1, add = VERTICAL[coordinate]
    for row in range(len(codes)):
        common = int(headers.common_exponents[row])
        for k in range(channels):
            for target, r in enumerate((r0, r1)):
                left = align(
                    codes[row, k, r, c0], int(exponents[row, k // 128, r, c0]), common
                )
                right = align(
                    codes[row, k, r, c1], int(exponents[row, k // 128, r, c1]), common
                )
                scratch[target, k] = left + right if plus else left - right
            value = int(scratch[0, k]) + (
                int(scratch[1, k]) if add else -int(scratch[1, k])
            )
            assert abs(value) <= 32512
            scratch[0, k] = value
        exponent, presence = normalize_digits(scratch[0], common, digits)
        yield CoordinateRow(
            row,
            borrowed[0],
            borrowed[1],
            exponent,
            presence,
            scratch.nbytes,
            digits.nbytes,
        )
