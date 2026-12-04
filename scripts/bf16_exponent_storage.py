"""Lossless max-relative exponent-window baseline, without calibration.

Each value retains sign/mantissa and a four-bit exponent category. Fourteen
normal exponents below the cell maximum and exponent zero have direct codes;
other exponents use an explicit byte tail. This reference combines established
shared-bias and escape coding. It makes no new-codec or hardware speed claim.
"""

from dataclasses import dataclass

import numpy as np

from bf16_quantizer_storage import bf16_bits

GROUPS = (16, 32, 64, 128, 256)


@dataclass(frozen=True)
class ExponentSource:
    payload: np.ndarray
    maxima: np.ndarray
    offsets: np.ndarray
    tails: np.ndarray
    shape: tuple[int, int]
    group: int

    @property
    def payload_bytes(self):
        return sum(
            a.nbytes for a in (self.payload, self.maxima, self.offsets, self.tails)
        )


def encode(values, *, group=32):
    raw = bf16_bits(values)
    if group not in GROUPS or raw.shape[1] % group:
        raise ValueError("supported whole-cell source geometry required")
    raw = raw.reshape(len(raw), -1, group)
    maxima = (raw & 32767).max(axis=-1)
    exponent = (raw >> 7) & 255
    delta = (maxima[..., None] >> 7).astype(np.int16) - exponent
    category = np.where(exponent == 0, 14, np.where(delta < 14, delta, 15))
    escaped = category == 15
    codes = ((raw & 127) | ((raw >> 15) << 7) | (category << 8)).astype(np.uint16)
    bits = ((codes[..., None] >> np.arange(12, dtype=np.uint16)) & 1).astype(np.uint8)
    payload = np.packbits(
        bits.reshape(*codes.shape[:-1], group * 12), axis=-1, bitorder="little"
    )
    cumulative = np.r_[
        np.uint64(0), np.cumsum(escaped.sum(-1, dtype=np.uint64).ravel())
    ]
    if cumulative[-1] > np.iinfo(np.uint32).max:
        raise ValueError("tail arena exceeds uint32 offset domain")
    return ExponentSource(
        payload,
        maxima,
        cumulative.astype(np.uint32),
        exponent[escaped].astype(np.uint8),
        tuple(values.shape),
        group,
    )


def decode(source):
    group = source.group
    if (
        group not in GROUPS
        or source.payload.dtype != np.uint8
        or source.payload.ndim != 3
        or source.payload.shape[-1] != group * 12 // 8
        or source.maxima.dtype != np.uint16
        or source.maxima.shape != source.payload.shape[:-1]
        or source.shape != (source.payload.shape[0], source.payload.shape[1] * group)
        or np.any(source.maxima >= 0x7F80)
    ):
        raise ValueError("finite source headers and packed geometry required")
    bits = np.unpackbits(source.payload, axis=-1, bitorder="little").reshape(
        *source.maxima.shape, group, 12
    )
    codes = np.sum(
        bits.astype(np.uint16) << np.arange(12, dtype=np.uint16),
        axis=-1,
        dtype=np.uint16,
    )
    category = codes >> 8
    escaped = category == 15
    offsets = np.r_[np.uint64(0), np.cumsum(escaped.sum(-1, dtype=np.uint64).ravel())]
    if (
        source.offsets.dtype != np.uint32
        or not np.array_equal(source.offsets, offsets)
        or source.tails.dtype != np.uint8
        or source.tails.ndim != 1
        or source.tails.size != offsets[-1]
        or np.any((source.tails == 0) | (source.tails == 255))
    ):
        raise ValueError("finite exponent tails and matching offsets required")
    delta = (source.maxima[..., None] >> 7).astype(np.int16) - category
    if np.any((category < 14) & (delta <= 0)):
        raise ValueError("normal exponent category exceeds the cell range")
    exponent = np.where(category < 14, delta, 0).astype(np.uint16)
    exponent[escaped] = source.tails
    if np.any(
        escaped & ((source.maxima[..., None] >> 7).astype(np.int16) - exponent < 14)
    ):
        raise ValueError("escape exponent belongs in a direct category")
    raw = (codes & 127) | (((codes >> 7) & 1) << 15) | (exponent << 7)
    if not np.array_equal((raw & 32767).max(-1), source.maxima):
        raise ValueError("original cell maximum was not preserved")
    return (raw.reshape(source.shape).astype(np.uint32) << 16).view(np.float32)
