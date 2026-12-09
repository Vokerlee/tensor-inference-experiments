"""Established F(4,3) residue filtering with current-input interval admission.

Integer-value reference only: INT8 array modes, modular conversion and CRT
hardware are prospective. Range selection never computes a receiving product.
The small output products below are offline correctness oracles.
"""

from itertools import combinations
from math import gcd, prod

import numpy as np


MODULI = (253, 251, 247, 241)
B = np.array([
    [4, 0, -5, 0, 1, 0], [0, 4, 4, -1, -1, 0],
    [0, -4, 4, 1, -1, 0], [0, -2, -1, 2, 1, 0],
    [0, 2, -1, -2, 1, 0], [0, 4, 0, -5, 0, 1],
], dtype=np.int64)
H = np.array([
    [6, 0, 0], [4, 4, 4], [4, -4, 4],
    [1, 2, 4], [1, -2, 4], [0, 0, 24],
], dtype=np.int64)
A = np.array([
    [1, 1, 1, 1, 1, 0], [0, 1, -1, 2, -2, 0],
    [0, 1, 1, 4, 4, 0], [0, 1, -1, 8, -8, 1],
], dtype=np.int64)


def validate_moduli(moduli):
    if (not moduli or any(not 2 < p <= 253 or gcd(p, 24) != 1 for p in moduli)
            or any(gcd(p, q) != 1 for p, q in combinations(moduli, 2))):
        raise ValueError("pairwise coprime INT8 moduli invertible against 24 required")


def current_intervals(source, weights):
    """Use live regional min/max and prepared positive/negative weight sums."""
    if (source.dtype != np.int8 or weights.dtype != np.int8
            or source.shape[-2:] != (6, 6) or weights.shape[-2:] != (3, 3)
            or source.shape[1] != weights.shape[1] or not 1 <= source.shape[1] <= 256):
        raise ValueError("matched regional INT8 source and kernel groups required")
    low = source.min((1, 2, 3)).astype(np.int64)
    high = source.max((1, 2, 3)).astype(np.int64)
    positive = np.maximum(weights, 0).sum((1, 2, 3), dtype=np.int64)
    negative = np.minimum(weights, 0).sum((1, 2, 3), dtype=np.int64)
    lower = low[:, None] * positive + high[:, None] * negative
    upper = high[:, None] * positive + low[:, None] * negative
    maximum = np.maximum(abs(low), abs(high))
    symmetric = maximum[:, None] * (positive - negative)
    return dict(lower=lower, upper=upper, symmetric=symmetric,
                static=127 * (positive - negative), low=low, high=high,
                positive=positive, negative=negative)


def residue_counts(width, moduli=MODULI):
    validate_moduli(moduli)
    periods = np.cumprod(moduli, dtype=np.int64)
    counts = np.searchsorted(periods, np.asarray(width), side="right") + 1
    if np.any(np.asarray(width) < 0) or np.any(counts > len(moduli)):
        raise ValueError("range is negative or exceeds the available residue basis")
    return counts.astype(np.int8)


def centered(values, modulus):
    result = np.remainder(values, modulus)
    return np.where(result > modulus // 2, result - modulus, result).astype(np.int8)


def transforms(source, weights, modulus):
    validate_moduli((modulus,))
    left = B @ source.astype(np.int64) @ B.T
    right = H @ weights.astype(np.int64) @ H.T
    left = left.transpose(2, 3, 0, 1).reshape(36, len(source), source.shape[1])
    right = right.transpose(2, 3, 1, 0).reshape(36, weights.shape[1], len(weights))
    return centered(left, modulus), centered(right * pow(576, -1, modulus), modulus)


def modular_outputs(source, weights, modulus):
    """Offline exact oracle; each plane has a K<=256 integer dot."""
    lhs, rhs = transforms(source, weights, modulus)
    products = lhs.astype(np.int64) @ rhs.astype(np.int64)
    planes = (products % modulus).reshape(6, 6, len(source), len(weights))
    planes = planes.transpose(2, 3, 0, 1)
    return (A @ planes @ A.T) % modulus


def reconstruct(residues, lower, upper, moduli=MODULI):
    """Unique lift into a supplied inclusive interval, not necessarily centered.

    A small observed residue is not a certificate: the interval must already
    be valid and narrower than the total period. No unknown reference used.
    """
    moduli = tuple(moduli)
    validate_moduli(moduli)
    period = prod(moduli)
    lower, upper = np.asarray(lower, dtype=np.int64), np.asarray(upper, dtype=np.int64)
    if (len(residues) != len(moduli) or np.any(upper < lower)
            or np.any(upper - lower >= period)):
        raise ValueError("a nonempty uniquely reconstructible interval is required")
    result = np.zeros_like(np.asarray(residues[0]), dtype=np.int64)
    for residue, modulus in zip(residues, moduli, strict=True):
        factor = period // modulus
        result = (result + np.asarray(residue, dtype=np.int64)
                  * factor * pow(factor, -1, modulus)) % period
    lifted = lower + (result - lower) % period
    if np.any(lifted > upper):
        raise ValueError("residues are inconsistent with the supplied interval")
    return lifted


def direct_outputs(source, weights):
    result = np.zeros((len(source), len(weights), 4, 4), dtype=np.int64)
    coefficients = weights.astype(np.int64)
    for y in range(4):
        for x in range(4):
            window = source[:, :, y:y + 3, x:x + 3].astype(np.int64)
            result[:, :, y, x] = np.einsum("mcyx,ncyx->mn", window, coefficients)
    return result
