"""Packed direct-RNE codes for linear INT8 and one declared lower width.

A fine integer plus one carry bit preserves both direct queries at the SAME
current group maximum. A constant integer table decodes the chosen coarse
code. This does not preserve raw floating point or arbitrary later regrouping.
Appended rounding metadata and nested representations are established ideas;
this reference makes no broad novelty or target-performance claim.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

GROUPS = (32, 64, 128, 256)
TINY = np.finfo(np.float32).tiny


def width_limit(width):
    if not isinstance(width, int) or isinstance(width, bool) or not 2 <= width <= 7:
        raise ValueError(
            "a declared integer coarse width from two to seven is required"
        )
    return 2 ** (width - 1) - 1


@lru_cache(maxsize=6)
def base_table(width):
    limit = width_limit(width)
    fine = np.arange(-127, 128, dtype=np.int16)
    # Floor division is intentional for negative numerators. This equals
    # nearest rounding of L*(q8-1/2)/127 with half ties directed downward.
    table = ((limit * (2 * fine.astype(np.int32) - 1) + 126) // 254).astype(np.int8)
    table.flags.writeable = False
    return table


def linear_steps(maximum, limit):
    """Upward FP32 scale for exact FP32 maxima, or one for a zero group.

    Binary64 distinguishes each nonexact quotient from its adjacent FP32
    values for these <=127 integer divisors. Only normal FP32 scales are
    admitted; the producer must retain another representation if rejected.
    """
    if (
        maximum.dtype != np.float32
        or not np.isfinite(maximum).all()
        or np.any(maximum < 0)
    ):
        raise ValueError("finite nonnegative FP32 maxima required")
    exact = np.where(maximum > 0, maximum.astype(np.float64) / limit, 1)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        scale = exact.astype(np.float32)
        scale = np.where(
            scale.astype(np.float64) < exact,
            np.nextafter(scale, np.float32(np.inf)),
            scale,
        )
    if not np.isfinite(scale).all() or np.any(scale < TINY):
        raise ValueError(
            "normal finite FP32 scales required; preserve a separate fallback"
        )
    return scale


@dataclass(frozen=True)
class PairSource:
    payload: np.ndarray
    maxima: np.ndarray
    shape: tuple[int, int]
    group: int
    coarse_width: int

    @property
    def payload_bytes(self):
        return self.payload.nbytes + self.maxima.nbytes


def encode(values, *, group=256, coarse_width=4):
    limit = width_limit(coarse_width)
    source = np.asarray(values)
    if (
        source.dtype != np.float32
        or source.ndim != 2
        or min(source.shape) < 1
        or group not in GROUPS
        or source.shape[-1] % group
        or not np.isfinite(source).all()
    ):
        raise ValueError(
            "nonempty finite FP32 rows with aligned group geometry required"
        )
    cells = source.reshape(len(source), -1, group)
    maximum = np.max(np.abs(cells), axis=-1)
    fine_step = linear_steps(maximum, 127)
    coarse_step = linear_steps(maximum, limit)
    fine = np.rint(np.divide(cells, fine_step[..., None], dtype=np.float32)).astype(
        np.int16
    )
    coarse = np.rint(np.divide(cells, coarse_step[..., None], dtype=np.float32)).astype(
        np.int16
    )
    if np.any(np.abs(fine) > 127) or np.any(np.abs(coarse) > limit):
        raise ValueError("contained integer code exceeds its declared range")
    carry = coarse - base_table(coarse_width)[fine + 127]
    if np.any((carry < 0) | (carry > 1)):
        raise ValueError("one-bit continuation contract failed")
    words = (fine & 255).astype(np.uint16) | (carry.astype(np.uint16) << 8)
    bits = ((words[..., None] >> np.arange(9, dtype=np.uint16)) & 1).astype(np.uint8)
    payload = np.packbits(
        bits.reshape(*maximum.shape, group * 9), axis=-1, bitorder="little"
    )
    # Exact BF16 maxima use two bytes; general FP32 inputs retain four bytes.
    raw = maximum.view(np.uint32)
    headers = (
        (raw >> 16).astype(np.uint16) if np.all((raw & 65535) == 0) else maximum.copy()
    )
    return PairSource(payload, headers, tuple(source.shape), group, coarse_width)


def maxima_value(source):
    if source.maxima.dtype == np.uint16:
        if np.any(source.maxima >= 0x7F80):
            raise ValueError("finite positive BF16 maximum headers required")
        return (source.maxima.astype(np.uint32) << 16).view(np.float32)
    if source.maxima.dtype == np.float32:
        if not np.isfinite(source.maxima).all() or np.any(source.maxima < 0):
            raise ValueError("finite nonnegative FP32 maximum headers required")
        return source.maxima
    raise ValueError("BF16 or FP32 maximum headers required")


def decode(source, *, width):
    width_limit(source.coarse_width)
    if (
        not isinstance(width, int)
        or isinstance(width, bool)
        or width not in (8, source.coarse_width)
    ):
        raise ValueError("only the declared width pair is preserved")
    if (
        source.group not in GROUPS
        or source.payload.dtype != np.uint8
        or source.payload.ndim != 3
        or source.payload.shape[-1] != source.group * 9 // 8
        or source.maxima.shape != source.payload.shape[:-1]
        or source.shape
        != (source.payload.shape[0], source.payload.shape[1] * source.group)
    ):
        raise ValueError("matching packed source and maximum geometry required")
    maximum = maxima_value(source)
    fine_step = linear_steps(maximum, 127)
    coarse_step = linear_steps(maximum, width_limit(source.coarse_width))
    bits = np.unpackbits(source.payload, axis=-1, bitorder="little").reshape(
        *source.maxima.shape, source.group, 9
    )
    words = np.sum(
        bits.astype(np.uint16) << np.arange(9, dtype=np.uint16),
        axis=-1,
        dtype=np.uint16,
    )
    fine = (words & 255).astype(np.uint8).view(np.int8)
    if np.any(fine == -128):
        raise ValueError("symmetric fine integer code -128 is forbidden")
    carry = (words >> 8).astype(np.int16)
    coarse = (
        base_table(source.coarse_width)[fine.astype(np.int16) + 127].astype(np.int16)
        + carry
    )
    if np.any(np.abs(coarse) > width_limit(source.coarse_width)):
        raise ValueError("coarse code exceeds declared range")
    if np.any((maximum == 0)[..., None] & ((fine != 0) | (carry != 0))):
        raise ValueError("zero maximum has nonzero query data")
    codes = fine if width == 8 else coarse.astype(np.int8)
    return codes.reshape(source.shape), fine_step if width == 8 else coarse_step
