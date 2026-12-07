"""Conservative source-window headroom selection from producer statistics.

All certificate arithmetic uses bounded nonnegative integers. It controls the
norm error of an unfolded source window, NOT relative convolution output or
network quality. No receiving matrix multiplication is used by the selector.
"""

from dataclasses import dataclass
from math import isqrt

import numpy as np

from producer_headroom_headers import CELL, ERROR_NUMERATORS, ZERO, fields


FRACTION_BITS = 32


@dataclass(frozen=True)
class Certificate:
    reference_exponent: int
    anchor_exponent: int
    energy_lower_q32: int
    birth_error_upper_q32: int
    alignment_error_upper_q32: int

    def accepts(self, numerator, denominator):
        if not (type(numerator) is int and type(denominator) is int):
            raise ValueError("a positive rational tolerance is required")
        if not 0 < numerator < denominator <= 10000:
            raise ValueError("require 0 < numerator < denominator <=10000")
        lower = isqrt(self.energy_lower_q32)
        birth = ceil_sqrt(self.birth_error_upper_q32)
        alignment = ceil_sqrt(self.alignment_error_upper_q32)
        if lower == 0:
            return birth == alignment == 0
        return (
            denominator * alignment + (denominator + numerator) * birth
            <= numerator * lower
        )


def ceil_sqrt(value):
    root = isqrt(value)
    return root + (root * root != value)


def scaled(value, exponent, *, upper):
    """Directed rounding of value * 2**(exponent+32), with no FP operation."""
    if not 0 <= value < 1 << 64:
        raise ValueError("a nonnegative UINT64 coefficient is required")
    if value == 0:
        return 0
    shift = exponent + FRACTION_BITS
    if shift >= 0:
        if shift >= 64 or value > ((1 << 64) - 1) >> shift:
            raise ValueError("scaled coefficient exceeds UINT64")
        return value << shift
    # Very quiet BF16 cells may be hundreds of exponent bits below the anchor.
    # Sticky-zero handling avoids an unbounded-width denominator in that case.
    if -shift >= 64:
        return int(upper)
    quotient, remainder = divmod(value, 1 << -shift)
    return quotient + bool(upper and remainder)


def certificate(packets, headroom, *, mode="compact", taps=None):
    """At most 32 source-cell headers per K256/F2 window.

    compact: 16-bit packets; exponent-only: same exponent/zero information,
    universal error bound and conservative energy from max-code>=64;
    wide-taps: exact code energy and integer Q0.8-residual squared upper sum,
    requiring additional metadata. It is not an exact source-error oracle.
    """
    if packets.ndim != 1 or not 1 <= len(packets) <= 32 or headroom not in range(7):
        raise ValueError("one K256 window and headroom in [0,6] required")
    if mode not in ("compact", "exponent-only", "wide-taps"):
        raise ValueError("unknown statistic mode")
    e, logarithm, buckets = fields(packets)
    if mode == "wide-taps":
        if taps is None or any(
            a.dtype != np.int64 or a.shape != packets.shape for a in taps
        ):
            raise ValueError(
                "wide code-energy and residual-squared INT64 taps required"
            )
        if np.any((taps[0] < 0) | (taps[0] > CELL * 127**2)) or np.any(
            (taps[1] < 0) | (taps[1] > CELL * 128**2)
        ):
            raise ValueError("wide tap overflow")
        if np.any((taps[0] == 0) != (logarithm == ZERO)):
            raise ValueError("wide energy disagrees with packet zero flag")
    live = logarithm != ZERO
    energetic = live | (buckets != 0)
    anchor = int(e[energetic].max()) if energetic.any() else 0
    reference = (
        max(int(e[live].min()), int(e[live].max()) - headroom) if live.any() else 0
    )
    lower = birth = alignment = 0
    for j in range(len(packets)):
        exponent = int(e[j])
        if mode == "wide-taps":
            low_energy = high_energy = int(taps[0][j])
            error, error_power = int(taps[1][j]), -16
        elif mode == "exponent-only":
            low_energy = 64**2 if live[j] else 0
            high_energy = CELL * 127**2 if live[j] else 0
            # A zero code cell in the actual containing-scale BF16 domain is
            # an all-zero source. Retain the defensive positive-error case.
            error = 4 * CELL if live[j] or buckets[j] != 0 else 0
            error_power = -4
        else:
            low_energy = 1 << int(logarithm[j]) if live[j] else 0
            high_energy = 2 * low_energy - 1 if live[j] else 0
            error, error_power = ERROR_NUMERATORS[buckets[j]], -4
        difference = 2 * (exponent - anchor)
        lower += scaled(low_energy, difference, upper=False)
        birth += scaled(error, difference + error_power, upper=True)
        if live[j] and exponent < reference:
            alignment += min(
                scaled(CELL, 2 * (reference - anchor) - 2, upper=True),
                scaled(high_energy, difference, upper=True),
            )
    if max(lower, birth, alignment) >= 1 << 64:
        raise AssertionError("certificate accumulator exceeded UINT64")
    return Certificate(reference, anchor, lower, birth, alignment)


def select(packets, numerator, denominator, *, mode="compact", taps=None):
    """Smallest certified h; -1 explicitly requests original-BF16 fallback."""
    for h in range(7):
        result = certificate(packets, h, mode=mode, taps=taps)
        if result.accepts(numerator, denominator):
            return h, result
    return -1, None


def reconcile(codes, exponents, headroom):
    """Numerical reference: (..., cells, 128) symmetric codes in one window."""
    if (
        codes.dtype != np.int8
        or codes.ndim < 2
        or codes.shape[-1] != CELL
        or exponents.dtype != np.int32
        or exponents.shape != codes.shape[:-1]
        or not 1 <= codes.shape[-2] <= 32
        or headroom not in range(7)
        or np.any(codes == -128)
        or np.any((exponents < -139) | (exponents > 122))
    ):
        raise ValueError("BF16-domain producer cells and h in [0,6] required")
    live = np.any(codes != 0, axis=-1)
    minimum = np.where(live, exponents, 10000).min(-1)
    maximum = np.where(live, exponents, -10000).max(-1)
    reference = np.where(
        live.any(-1), np.maximum(minimum, maximum - headroom), 0
    ).astype(np.int32)
    shift = np.where(live, exponents - reference[..., None], 0)
    magnitude = np.abs(codes.astype(np.int32))
    right = (-shift).clip(0, 8)[..., None]
    base = magnitude >> right
    remainder = magnitude - (base << right)
    divisor = np.left_shift(np.int32(1), right)
    increment = (2 * remainder > divisor) | (
        (2 * remainder == divisor) & (base % 2 == 1)
    )
    rounded = np.where(codes < 0, -(base + increment), base + increment)
    aligned = np.where(
        shift[..., None] >= 0,
        codes.astype(np.int32) << shift.clip(0, 6)[..., None],
        rounded,
    ).astype(np.int32)
    assert np.abs(aligned).max(initial=0) <= 127 << headroom
    return aligned, reference
