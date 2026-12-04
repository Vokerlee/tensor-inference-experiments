"""Finite-domain upper bounds for tails discarded by the eleven-bit source.

A positive tail-power sum retains a deterministic source-error norm for allowed
later RNE queries. A weaker header/count bound needs no stored power scalar.
Neither retains error direction or an existing fractional/stochastic observer.
"""

from fractions import Fraction

import numpy as np

from bf16_quantizer_storage import GROUP, RANK_MAX, bf16_bits
from positive_fp32 import TINY, Upper


def tail_inputs(values):
    raw = bf16_bits(values).reshape(len(values), -1, GROUP)
    magnitude = raw & 32767
    maximum = magnitude.max(-1)
    base = np.maximum(maximum.astype(np.int32) - RANK_MAX, 0).astype(np.uint16)
    discarded = magnitude <= base[..., None]
    tail = np.where(discarded, values.reshape(raw.shape), np.float32(0))
    return tail, base, discarded.sum(-1, dtype=np.uint32)


def sum_upper_coefficient():
    """Upward constant exceeding 1/(1-gamma_32), u=2^-24.

    BF16 squares are exact FP32 when normal. At most 32 nonnegative additions
    have relative error gamma_32. This constant preparation is not per-cell
    rational arithmetic in a deployed implementation.
    """
    exact = Fraction((1 << 24) - GROUP, (1 << 24) - 2 * GROUP)
    value = np.float32(float(exact))
    if Fraction(float(value)) < exact:
        value = np.nextafter(value, np.float32(np.inf))
    return value


def energy_upper(values):
    """One FP32 upper power per cell plus a validity flag.

    Nonzero squares must be finite normal, and the sum/correction finite.
    Invalid cells carry zero with valid=False; callers must preserve/fallback
    or decline the optimization, never interpret that zero as a valid bound.
    """
    tail, _, _ = tail_inputs(values)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        square = np.multiply(tail, tail, dtype=np.float32)
        total = np.sum(square, axis=-1, dtype=np.float32)
        corrected = np.multiply(total, sum_upper_coefficient(), dtype=np.float32)
        upward = np.where(
            total > 0, np.nextafter(corrected, np.float32(np.inf)), np.float32(0)
        )
    valid = (
        np.all((tail == 0) | (np.isfinite(square) & (square >= TINY)), axis=-1)
        & np.isfinite(total)
        & np.isfinite(upward)
    )
    return Upper(np.where(valid, upward, np.float32(0)), valid)


def header_upper(values):
    """No stored power: number of reconstructed zeros times largest tail².

    The zero count can be obtained from compact codes. It includes genuine
    zeros and therefore can be loose. Both extrema and the zero count are
    already derivable from the declared compact cell, without original tails.
    """
    _, base, count = tail_inputs(values)
    largest = (base.astype(np.uint32) << 16).view(np.float32)
    exact = Upper.exact(largest)
    return exact.multiply(exact).multiply(Upper.exact(count.astype(np.float32)))
