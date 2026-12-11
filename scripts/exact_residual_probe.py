"""Quantizer-aware direct residual observation under explicit format contracts.

TwoSum is a diagnostic exactness check, not a proposed FP64 hardware unit.
Unclipped nearest POT quantization has a cheaper static Sterbenz argument.
"""

from fractions import Fraction
import math

import numpy as np

from array_evidence_audit import round_bf16
from paired_probe_native import gamma
from probe_receiver_witness_headroom import quantize


def residual_format(source, candidate):
    if source.shape != candidate.shape or not np.isfinite(source).all() or not np.isfinite(candidate).all():
        raise ValueError("Matching finite BF16 operands required")
    for operand in (source, candidate):
        np.testing.assert_array_equal(round_bf16(operand).astype(float), operand)
    # Error-free TwoSum(candidate, -source); BF16 values are in FP64 range.
    negative = -source.astype(float)
    q = candidate.astype(float)
    high = q + negative
    part = high - q
    low = (q - (high - part)) + (negative - part)
    with np.errstate(over="ignore", invalid="ignore"):
        reconstructed = round_bf16(high).astype(float)
    exact = (low == 0) & (reconstructed == high)
    return high, exact, low


def group_maxima(source, residual, *, nearest):
    measured, prescribed = [], []
    for first in range(0, source.shape[1], 256):
        x = source[:, first:first + 256]
        d = residual[:, first:first + 256]
        _, exponent = quantize(x, 8, 1)
        upper = np.ldexp(np.ones_like(exponent, dtype=float), exponent)[:, 0]
        if nearest:
            upper /= 2
        upper = np.where(np.max(np.abs(x), axis=1) == 0, 0, upper)
        maximum = np.max(np.abs(d), axis=1)
        assert np.all(maximum <= upper)
        measured.append(maximum); prescribed.append(upper)
    return np.stack(measured, axis=1), np.stack(prescribed, axis=1)


def direct_squared_allowances(maxima, digits, exponents, banks, probes):
    """Uniform per-entry bound from group maxima, without a receiving GEMM."""
    planes, _, reduction = digits.shape
    depth = 128 + math.ceil(reduction / 128) * planes
    factor = gamma(depth)
    weighted_digits = sum(np.abs(digits[h].astype(np.int64)) * 256 ** h for h in range(planes))
    metadata = weighted_digits.reshape(banks, probes, reduction)
    result = []
    for bank in range(banks):
        squared = Fraction(0)
        for row in range(len(maxima)):
            bound = Fraction(0)
            for group, first in enumerate(range(0, reduction, 256)):
                last = min(first + 256, reduction)
                magnitude = int(metadata[bank, :, first:last].max())
                scale = Fraction(2) ** exponents[group]
                bound += (last - first) * scale * magnitude * Fraction(float(maxima[row, group]))
            squared += (factor * bound) ** 2
        result.append(squared)
    return result


def bit_words(values):
    values = np.asarray(values)
    if values.dtype != np.float32:
        raise ValueError("Binary32 outputs required for bit comparison")
    return np.ascontiguousarray(values).view(np.uint32)
