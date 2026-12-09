"""Packed BF16 word windows for a declared family of later INT queries.

Only the largest 1023 magnitude words below a cell's maximum survive exactly.
Smaller magnitudes become zero. Raw BF16 operations, arbitrary smaller scales,
FP8 casts and original signed-zero bits are outside this representation's contract.
"""

from dataclasses import dataclass

import numpy as np


def finite_words(words):
    if (
        not isinstance(words, np.ndarray)
        or words.dtype != np.uint16
        or words.ndim < 2
        or min(words.shape) < 1
        or words.shape[-1] % 8
        or np.any((words & 0x7FFF) > 0x7F7F)
    ):
        raise ValueError("finite BF16 words in nonempty, eight-aligned cells required")
    return words & np.uint16(0x7FFF)


def as_float32(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def pack_codes(codes):
    bits = ((codes[..., None] >> np.arange(11, dtype=np.uint16)) & 1).astype(np.uint8)
    return np.packbits(bits.reshape(*codes.shape[:-1], -1), axis=-1, bitorder="little")


@dataclass(frozen=True)
class QueryWindow:
    payload: np.ndarray
    maximum_words: np.ndarray
    cell_size: int

    @property
    def logical_bytes(self):
        return self.payload.nbytes + self.maximum_words.nbytes

    def decode_words(self):
        payload, maximum = self.payload, self.maximum_words
        if (
            not isinstance(payload, np.ndarray)
            or payload.dtype != np.uint8
            or payload.ndim < 2
            or not isinstance(maximum, np.ndarray)
            or maximum.dtype != np.uint16
            or maximum.shape != payload.shape[:-1]
            or self.cell_size < 1
            or self.cell_size % 8
            or payload.shape[-1] != self.cell_size * 11 // 8
            or np.any(maximum > 0x7F7F)
        ):
            raise ValueError("malformed query-window payload or header")
        bits = np.unpackbits(payload, axis=-1, bitorder="little")
        bits = bits.reshape(*maximum.shape, self.cell_size, 11).astype(np.uint16)
        codes = np.bitwise_or.reduce(bits << np.arange(11, dtype=np.uint16), axis=-1)
        signed = codes.astype(np.int16)
        signed = np.where(codes < 1024, signed, signed - 2048).astype(np.int16)
        if np.any(signed == -1024):
            raise ValueError("reserved query-window code")
        base = np.maximum(maximum.astype(np.int32) - 1023, 0)
        magnitudes = base[..., None] + np.abs(signed.astype(np.int32))
        magnitudes = np.where(signed == 0, 0, magnitudes)
        if np.any(magnitudes > maximum[..., None]):
            raise ValueError("query-window code exceeds its source maximum")
        sign = np.where(signed < 0, 0x8000, 0)
        return (magnitudes | sign).astype(np.uint16)


def encode(words):
    magnitudes = finite_words(words)
    maximum = magnitudes.max(axis=-1)
    base = np.maximum(maximum.astype(np.int32) - 1023, 0)
    delta = np.maximum(magnitudes.astype(np.int32) - base[..., None], 0)
    delta = np.where((words & 0x8000) != 0, -delta, delta)
    codes = (delta & 2047).astype(np.uint16)
    return QueryWindow(pack_codes(codes), maximum.copy(), words.shape[-1])


def divided_integer_codes(words, scales, bits=8):
    """Explicit FP32 divide, nearest-even integer rounding and symmetric clamp.

    Zero scale is permitted only for an all-zero cell. This helper neither
    substitutes a reciprocal nor enables flush-to-zero. Callers must establish
    the query admission condition separately.
    """
    magnitudes = finite_words(words)
    if not isinstance(bits, int) or not 2 <= bits <= 8:
        raise ValueError("integer code width must be between two and eight")
    scales = np.asarray(scales)
    if (
        scales.dtype != np.float32
        or scales.shape != words.shape[:-1]
        or not np.isfinite(scales).all()
        or np.any(scales < 0)
        or np.any((scales == 0) & np.any(magnitudes != 0, axis=-1))
    ):
        raise ValueError("finite FP32 scales aligned to cells required")
    values = as_float32(words)
    ratios = np.zeros_like(values)
    np.divide(values, scales[..., None], out=ratios, where=scales[..., None] != 0)
    maximum = (1 << (bits - 1)) - 1
    return np.clip(np.rint(ratios), -maximum, maximum).astype(np.int16)
