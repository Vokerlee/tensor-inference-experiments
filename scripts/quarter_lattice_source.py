"""Established round-to-odd applied to a bounded activation query carrier.

For u=x/2**E in [-120,120], signed j=RTO(4u) fits ten bits. Every half-integer
decision threshold maps to an even integer; exact comparisons are preserved.
This is a fixed query contract, not original-value recovery or a new rounding
mode. A separately declared magnitude254 domain needs eleven bits; magnitude510 needs twelve. NumPy
INT16 containers are not physically packed ten/eleven-bit transfers.
"""

from dataclasses import dataclass

import numpy as np

from integer_microscale_source import DECODE


FOUR_CUTS = np.array([2, 6, 10, 14, 20, 28, 40], np.int16)


def encode(values, exponents, *, maximum=120):
    """One FP32 bit decode with truncation/sticky; no per-value FP arithmetic.

    The last source axis is a K group; each group has one explicit binary E.
    The default domain matches the integer-microfactor reference. The explicit
    magnitude254 extension supports nested binary8/9-bit queries. The510
    extension supports an affine-normalized source with signed twelve-bit
    carriers; it changes no default arithmetic or query semantics.
    """
    x, e = np.asarray(values), np.asarray(exponents)
    if (
        type(maximum) is not int
        or maximum not in (120, 254, 510)
        or x.dtype != np.float32
        or x.ndim < 1
        or min(x.shape) < 1
        or e.shape != x.shape[:-1]
        or e.dtype not in (np.int16, np.int32)
        or np.any((e < -125) | (e > 120))
    ):
        raise ValueError(
            "FP32 source groups and matching admitted integer base exponents required"
        )
    bits = x.view(np.uint32)
    field = (bits >> 23) & 255
    if np.any(field == 255):
        raise ValueError("finite source required")
    mantissa = (bits & 0x7FFFFF) | np.where(field != 0, 1 << 23, 0).astype(np.uint32)
    source_exponent = np.where(field != 0, field.astype(np.int32) - 150, -149)
    shift = e.astype(np.int32)[..., None] - source_exponent - 2
    if np.any(shift < 0):
        raise ValueError("source exceeds the bounded quarter lattice")
    # Every FP32 significand has at most24 bits. Larger shifts discard it all.
    bounded = np.minimum(shift, 24).astype(np.uint32)
    truncated = mantissa >> bounded
    sticky = (mantissa & ((np.uint32(1) << bounded) - 1)) != 0
    magnitude = truncated | sticky.astype(np.uint32)
    if np.any(magnitude > 4 * maximum):
        raise ValueError("source magnitude exceeds the declared binary-base domain")
    signed = magnitude.astype(np.int16)
    return np.where((bits >> 31) != 0, -signed, signed).astype(np.int16)


def round_shift(carrier, shift, *, maximum=120):
    """Signed ties-to-even integer shift from the query-preserving carrier."""
    j = np.asarray(carrier)
    if (
        type(maximum) is not int
        or maximum not in (120, 254, 510)
        or j.dtype != np.int16
        or np.any(np.abs(j.astype(np.int32)) > 4 * maximum)
        or not 1 <= shift <= 15
    ):
        raise ValueError(
            "bounded INT16 quarter carrier and positive small shift required"
        )
    magnitude = np.abs(j.astype(np.int32))
    base = magnitude >> shift
    residual = magnitude & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    increment = (residual > half) | ((residual == half) & ((base & 1) != 0))
    rounded = base + increment
    return np.where(j < 0, -rounded, rounded).astype(np.int16)


@dataclass(frozen=True)
class Queries:
    fp4: np.ndarray
    pot5: np.ndarray
    reference8: np.ndarray
    factors: np.ndarray


def fp4_codes(carrier, factors):
    """Classify one declared integer-microfactor codebook per source row.

    This performs only the FP4 query, without a factor search, POT5 query or
    fine-reference query. Callers must account for the three comparisons.
    """
    cells, factors = np.asarray(carrier), np.asarray(factors)
    if (
        cells.dtype != np.int16
        or cells.ndim < 1
        or not cells.size
        or factors.shape != cells.shape[:-1]
        or factors.dtype.kind not in "iu"
        or np.any((factors < 1) | (factors > 10))
        or np.any(np.abs(cells.astype(np.int32)) > 480)
    ):
        raise ValueError(
            "bounded quarter rows and matching integer factors1..10 required"
        )
    magnitude = np.abs(cells)
    lower = np.zeros(cells.shape, np.int8)
    upper = np.full(cells.shape, 7, np.int8)
    for _ in range(3):
        middle = (lower + upper) // 2
        boundary = factors[..., None] * FOUR_CUTS[middle]
        right = (magnitude > boundary) | ((magnitude == boundary) & ((middle & 1) != 0))
        lower = np.where(right, middle + 1, lower).astype(np.int8)
        upper = np.where(right, upper, middle).astype(np.int8)
    raw = lower + (cells < 0).astype(np.int8) * 8
    return DECODE[factors[..., None] - 1, raw]


def queries(carrier):
    """Recover both original-source candidates and reference using only integers.

    The FP4 factors use nearest-even current G32 maxima, as in the direct
    integer-microfactor policy. Tails pad with exact zero and are cropped back.
    """
    j = np.asarray(carrier)
    if (
        j.dtype != np.int16
        or j.ndim < 1
        or not 1 <= j.shape[-1] <= 256
        or np.any(np.abs(j.astype(np.int32)) > 480)
    ):
        raise ValueError("bounded INT16 carrier with last width1..256 required")
    width = j.shape[-1]
    padded = np.pad(j, [(0, 0)] * (j.ndim - 1) + [(0, (-width) % 32)])
    cells = padded.reshape(*j.shape[:-1], -1, 32)
    magnitude = np.abs(cells)
    maximum = magnitude.max(axis=-1)
    lower = np.ones(maximum.shape, np.int8)
    upper = np.full(maximum.shape, 10, np.int8)
    for _ in range(4):
        middle = (lower + upper) // 2
        boundary = 48 * middle.astype(np.int16) + 24
        right = (maximum > boundary) | ((maximum == boundary) & ((middle & 1) != 0))
        lower = np.where(right, middle + 1, lower).astype(np.int8)
        upper = np.where(right, upper, middle).astype(np.int8)
    factors = lower
    fp4 = fp4_codes(cells, factors).reshape(*j.shape[:-1], -1)[..., :width]
    return Queries(fp4, round_shift(j, 5).astype(np.int8), round_shift(j, 2), factors)
