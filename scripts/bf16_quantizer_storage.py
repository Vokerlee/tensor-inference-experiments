"""Max-relative BF16 storage for contained nearest-integer quantizer inputs.

The dense reference keeps 1023 positive BF16 bit patterns below each cell
maximum, using a sign and ten-bit rank. Discarded tails quantize to integer
zero for any containing symmetric width2..8 grid on complete cells. Quantizer-only
storage does not preserve fractional observers, stochastic rounding, raw BF16
fallback or transforms before quantization. Optional
escapes restore every BF16 bit, including negative zero. No novelty, neural
quality, transform-reordering or target throughput claim is made.
"""

from dataclasses import dataclass

import numpy as np

GROUP = 32
RANK_MAX = 1023
ESCAPE = 1024


@dataclass(frozen=True)
class Source:
    payload: np.ndarray
    maxima: np.ndarray
    shape: tuple[int, int]
    tail_offsets: np.ndarray | None = None
    tails: np.ndarray | None = None

    @property
    def payload_bytes(self):
        arrays = (self.payload, self.maxima, self.tail_offsets, self.tails)
        return sum(a.nbytes for a in arrays if a is not None)


def bf16_bits(values):
    value = np.asarray(values)
    if (
        value.dtype != np.float32
        or value.ndim != 2
        or min(value.shape) < 1
        or value.shape[1] % GROUP
        or not np.isfinite(value).all()
    ):
        raise ValueError("finite BF16-representable FP32 rows aligned to32 required")
    words = np.ascontiguousarray(value).view(np.uint32)
    if np.any(words & 0xFFFF):
        raise ValueError("values must already be exactly representable in BF16")
    return (words >> 16).astype(np.uint16)


def pack(words):
    bits = ((words[..., None] >> np.arange(11, dtype=np.uint16)) & 1).astype(np.uint8)
    return np.packbits(
        bits.reshape(*words.shape[:-1], GROUP * 11), axis=-1, bitorder="little"
    )


def unpack(payload):
    if payload.dtype != np.uint8 or payload.ndim != 3 or payload.shape[-1] != 44:
        raise ValueError("32-value cells require44 packed bytes")
    bits = np.unpackbits(payload, axis=-1, bitorder="little").reshape(
        *payload.shape[:-1], GROUP, 11
    )
    return np.sum(
        bits.astype(np.uint16) << np.arange(11, dtype=np.uint16),
        axis=-1,
        dtype=np.uint16,
    )


def encode(values, *, lossless=False):
    raw = bf16_bits(values).reshape(len(values), -1, GROUP)
    absolute = raw & 0x7FFF
    maxima = absolute.max(axis=-1)
    base = np.maximum(maxima.astype(np.int32) - RANK_MAX, 0)
    rank = np.maximum(absolute.astype(np.int32) - base[..., None], 0).astype(np.uint16)
    words = rank | ((raw >> 15) << 10)
    words = np.where(rank > 0, words, 0).astype(np.uint16)
    offsets = tails = None
    if lossless:
        escaped = (rank == 0) & (raw != 0)
        words[escaped] = ESCAPE
        counts = escaped.sum(axis=-1, dtype=np.uint64).ravel()
        cumulative = np.r_[np.uint64(0), np.cumsum(counts, dtype=np.uint64)]
        if cumulative[-1] > np.iinfo(np.uint32).max:
            raise ValueError("tail arena exceeds uint32 offset domain")
        offsets = cumulative.astype(np.uint32)
        tails = raw[escaped].copy()
    return Source(pack(words), maxima, tuple(values.shape), offsets, tails)


def decode(source):
    words = unpack(source.payload)
    if (
        source.maxima.dtype != np.uint16
        or source.maxima.shape != words.shape[:-1]
        or tuple(source.shape) != (words.shape[0], words.shape[1] * GROUP)
        or np.any(source.maxima >= 0x7F80)
    ):
        raise ValueError("finite maxima and matching source geometry required")
    rank = words & RANK_MAX
    base = np.maximum(source.maxima.astype(np.int32) - RANK_MAX, 0)
    absolute = np.where(rank > 0, rank.astype(np.int32) + base[..., None], 0)
    if np.any(absolute > source.maxima[..., None]):
        raise ValueError("decoded value exceeds the declared cell maximum")
    raw = absolute.astype(np.uint16) | ((words >> 10) << 15)
    escaped = words == ESCAPE
    if source.tail_offsets is None:
        if source.tails is not None or escaped.any():
            raise ValueError("unexpected escape without a lossless tail arena")
    else:
        offsets = source.tail_offsets
        tails = source.tails
        counts = escaped.sum(axis=-1, dtype=np.uint64).ravel()
        expected = np.r_[np.uint64(0), np.cumsum(counts, dtype=np.uint64)]
        if (
            offsets.dtype != np.uint32
            or not np.array_equal(offsets, expected)
            or tails is None
            or tails.dtype != np.uint16
            or tails.ndim != 1
            or len(tails) != expected[-1]
            or np.any((tails & 0x7FFF) >= 0x7F80)
        ):
            raise ValueError(
                "tail offsets and finite payload must match escape markers"
            )
        raw[escaped] = tails
    if not np.array_equal((raw & 0x7FFF).max(axis=-1), source.maxima):
        raise ValueError("cell maximum was not preserved")
    return (raw.reshape(source.shape).astype(np.uint32) << 16).view(np.float32)
