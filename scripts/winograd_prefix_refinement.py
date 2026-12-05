"""Conditional lazy BF16-cache refinement before an explicit FP32 F2 graph.

Reuse the existing eleven-bit max-relative code, marking small tails as
unknown. The original BF16 backing remains resident elsewhere. Endpoint
evaluation encloses this graph's IEEE FP32 operations, rather than evaluating
an exact-real transform with an assumed rounded radius. Uncertain queries
fetch the union of required backing transactions and replay once. This is a
reference algorithm, not a cheap hardware implementation or a new codec.
"""

from dataclasses import dataclass

import numpy as np

from bf16_quantizer_storage import ESCAPE, RANK_MAX, bf16_bits, encode, unpack


MODES = ("header", "tail_max", "tail_interval")
ORIGINS = ((0, 0), (0, 2), (2, 0), (2, 2))
SUPPORT = ((0, 2), (1, 2), (1, 2), (1, 3))


def floating(words):
    return (np.asarray(words, dtype=np.uint32) << 16).view(np.float32)


@dataclass(frozen=True)
class Prefix:
    payload: np.ndarray
    maxima: np.ndarray
    tail_bounds: np.ndarray
    shape: tuple[int, int, int, int]
    mode: str

    @property
    def payload_bytes(self):
        return self.payload.nbytes + self.maxima.nbytes + self.tail_bounds.nbytes + 1


def make(patches, mode):
    if mode not in MODES or patches.ndim != 4 or patches.shape[-2:] != (6, 6):
        raise ValueError("a known prefix mode and NCHW six-by-six patches required")
    values = patches.transpose(0, 2, 3, 1).reshape(-1, patches.shape[1]).copy()
    raw = bf16_bits(values).reshape(len(values), -1, 32)
    source = encode(values, lossless=True)
    escaped = unpack(source.payload) == ESCAPE
    tails = np.where(escaped, floating(raw), np.float32(0))
    if mode == "header":
        bounds = np.empty((*source.maxima.shape, 0), np.uint16)
    elif mode == "tail_max":
        bounds = np.max(np.where(escaped, raw & 32767, 0), axis=-1)[..., None]
    else:
        endpoints = np.stack((tails.min(-1), tails.max(-1)), axis=-1)
        bounds = (endpoints.view(np.uint32) >> 16).astype(np.uint16)
    return Prefix(
        source.payload,
        source.maxima,
        bounds,
        (len(patches), 6, 6, patches.shape[1]),
        mode,
    )


def bounds(prefix):
    if prefix.mode not in MODES:
        raise ValueError("unknown prefix mode")
    words = unpack(prefix.payload)
    rows, height, width, channels = prefix.shape
    shape = (rows * height * width, channels // 32)
    fields = MODES.index(prefix.mode)
    if (height, width) != (6, 6) or min(prefix.shape) < 1 or channels % 32:
        raise ValueError("invalid source geometry")
    if (
        prefix.maxima.dtype != np.uint16
        or prefix.maxima.shape != shape
        or words.shape != (*shape, 32)
        or np.any(prefix.maxima >= 0x7F80)
        or prefix.tail_bounds.dtype != np.uint16
        or prefix.tail_bounds.shape != (*shape, fields)
    ):
        raise ValueError("invalid prefix headers")
    base = np.maximum(prefix.maxima.astype(np.int32) - RANK_MAX, 0)
    rank = words & RANK_MAX
    magnitude = np.where(rank > 0, base[..., None] + rank, 0)
    if np.any(magnitude > prefix.maxima[..., None]):
        raise ValueError("prefix code exceeds cell maximum")
    center = floating(magnitude | ((words >> 10) << 15))
    unknown = words == ESCAPE
    center = np.where(unknown, np.float32(0), center)
    if not np.array_equal(np.max(np.abs(center), axis=-1), floating(prefix.maxima)):
        raise ValueError("prefix does not retain its declared maximum")
    if prefix.mode == "header":
        high = floating(base)
        low = -high
    elif prefix.mode == "tail_max":
        if np.any(prefix.tail_bounds[..., 0] > base):
            raise ValueError("tail maximum exceeds rank cutoff")
        high = floating(prefix.tail_bounds[..., 0])
        low = -high
    else:
        low, high = (floating(prefix.tail_bounds[..., index]) for index in (0, 1))
        cutoff = floating(base)
        if (
            not np.isfinite(low).all()
            or not np.isfinite(high).all()
            or np.any(low > 0)
            or np.any(high < 0)
            or np.any(-low > cutoff)
            or np.any(high > cutoff)
        ):
            raise ValueError("tail interval exceeds the rank cutoff")
    lower = np.where(unknown, low[..., None], center).reshape(prefix.shape)
    upper = np.where(unknown, high[..., None], center).reshape(prefix.shape)
    if np.max(floating(prefix.maxima)) > np.finfo(np.float32).max / 8:
        raise ValueError("prototype excludes overflowing FP32 transform endpoints")
    return lower, upper, unknown.reshape(prefix.shape)


def interval_f2(lower, upper):
    def pass_axis(lo, hi):
        return (
            np.stack(
                (
                    lo[..., 0, :] - hi[..., 2, :],
                    lo[..., 1, :] + lo[..., 2, :],
                    lo[..., 2, :] - hi[..., 1, :],
                    lo[..., 1, :] - hi[..., 3, :],
                ),
                axis=-2,
            ),
            np.stack(
                (
                    hi[..., 0, :] - lo[..., 2, :],
                    hi[..., 1, :] + hi[..., 2, :],
                    hi[..., 2, :] - lo[..., 1, :],
                    hi[..., 1, :] - lo[..., 3, :],
                ),
                axis=-2,
            ),
        )

    lo, hi = [
        np.stack(
            [value[:, y : y + 4, x : x + 4].transpose(0, 3, 1, 2) for y, x in ORIGINS],
            axis=1,
        )
        for value in (lower, upper)
    ]
    lo, hi = pass_axis(lo, hi)
    lo, hi = pass_axis(lo.swapaxes(-1, -2), hi.swapaxes(-1, -2))
    lo, hi = lo.swapaxes(-1, -2), hi.swapaxes(-1, -2)
    return [
        value.reshape(*value.shape[:3], 16).transpose(0, 1, 3, 2) for value in (lo, hi)
    ]


def exponents(maximum):
    fraction, power = np.frexp(maximum)
    result = power.astype(np.int16) - 7
    result += fraction > np.float32(127 / 128)
    return np.where(maximum > 0, result, 0).astype(np.int16)


def certify(lower, upper, *, fractional):
    rows, tiles, planes, channels = lower.shape
    padding = ((0, 0), (0, 0), (0, 0), (0, (-channels) % 256))
    lo, hi = [
        np.pad(value, padding).reshape(rows, tiles, planes, -1, 256)
        for value in (lower, upper)
    ]
    amin = np.where(lo > 0, lo, np.where(hi < 0, -hi, np.float32(0))).max(-1)
    amax = np.maximum(np.abs(lo), np.abs(hi)).max(-1)
    low_e, high_e = exponents(amin), exponents(amax)
    # Zero uses canonical e0; e(max) is monotone only for strictly positive max.
    header = (amax == 0) | ((amin > 0) & (low_e == high_e))
    if np.any((amax > 0) & (high_e < -126)):
        raise ValueError("prototype requires normal FP32 quantization steps")
    normalized_lo = np.ldexp(lo, -high_e[..., None])
    normalized_hi = np.ldexp(hi, -high_e[..., None])
    qlo, qhi = np.rint(normalized_lo), np.rint(normalized_hi)
    bad = (~header[..., None]) | (qlo != qhi)
    e7lo = None
    if fractional:
        e7lo = np.rint((qlo - normalized_hi) * np.float32(128))
        e7hi = np.rint((qlo - normalized_lo) * np.float32(128))
        bad |= e7lo != e7hi
    return dict(
        header=header,
        exponent=high_e,
        bad=bad.reshape(rows, tiles, planes, -1)[..., :channels],
        codes=qlo.astype(np.int8),
        fractional=e7lo.astype(np.int16) if fractional else None,
    )


def dependencies(bad, escaped):
    needed = np.zeros_like(escaped)
    for tile, (top, left) in enumerate(ORIGINS):
        for y in range(4):
            for x in range(4):
                for dy in SUPPORT[y]:
                    for dx in SUPPORT[x]:
                        needed[:, top + dy, left + dx] |= bad[:, tile, y * 4 + x]
    return needed & escaped


def query(prefix, reader, *, transaction_bytes, fractional=False, word_addresses=None):
    if transaction_bytes not in (2, 32, 64):
        raise ValueError(
            "two-byte scalar or declared32/64-byte backing transactions required"
        )
    lower, upper, escaped = bounds(prefix)
    first = certify(*interval_f2(lower, upper), fractional=fractional)
    needed = dependencies(first["bad"], escaped)
    words_per_block = transaction_bytes // 2
    requested = np.flatnonzero(needed.ravel())
    addresses = (
        np.arange(lower.size, dtype=np.int64)
        if word_addresses is None
        else np.asarray(word_addresses).ravel()
    )
    if (
        addresses.dtype != np.int64
        or addresses.shape != (lower.size,)
        or np.any(addresses < -1)
    ):
        raise ValueError(
            "INT64 backing-word addresses or implicit-padding sentinel required"
        )
    if np.any(addresses[requested] < 0):
        raise ValueError("implicit padding must have an exact prefix")
    blocks = np.unique(addresses[requested] // words_per_block)
    fetched = np.flatnonzero(
        (addresses >= 0) & np.isin(addresses // words_per_block, blocks)
    )
    if len(fetched):
        values = reader(fetched)
        if (
            values.dtype != np.float32
            or values.shape != fetched.shape
            or not np.isfinite(values).all()
        ):
            raise ValueError(
                "backing reader must return finite BF16-representable FP32 words"
            )
        if np.any(values.view(np.uint32) & 0xFFFF):
            raise ValueError("backing reader returned non-BF16 values")
        if np.any(
            (values < lower.ravel()[fetched]) | (values > upper.ravel()[fetched])
        ):
            raise ValueError("backing values contradict the declared prefix bounds")
        lower.ravel()[fetched] = values
        upper.ravel()[fetched] = values
    final = (
        certify(*interval_f2(lower, upper), fractional=fractional)
        if len(fetched)
        else first
    )
    if not final["header"].all() or final["bad"].any():
        raise ValueError("one-pass dependency refinement failed to settle the query")
    return dict(
        **final,
        initial_bad=first["bad"],
        initial_header_stable=first["header"],
        required_source_values=needed,
        fetched_source_indices=fetched,
        backing_transactions=len(blocks),
        backing_transaction_bytes=len(blocks) * transaction_bytes
    )
