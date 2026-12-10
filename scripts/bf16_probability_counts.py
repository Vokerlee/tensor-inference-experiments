"""Exact finite threshold counts for BF16 values on a covering POT grid.

This research helper operates on BF16 words and integer shifts. It avoids
forming 1 minus a tiny fraction for negative inputs. It does not generate coins.
"""

import numpy as np


def probability_counts(words, scale_exponents, random_bits=8):
    words = np.asarray(words, dtype=np.uint16)
    exponent = ((words >> 7) & 255).astype(np.int64)
    if np.any(exponent == 255):
        raise ValueError('Only finite BF16 inputs are supported')
    mantissa = (words & 127).astype(np.int64) + (exponent != 0) * 128
    power = np.maximum(exponent, 1) - 134
    shift = np.asarray(scale_exponents, dtype=np.int64) - power
    if np.any((mantissa != 0) & (shift < 1)):
        raise ValueError('Use a covering coarse grid with magnitude below 128')
    if not 1 <= random_bits <= 15:
        raise ValueError('This helper supports 1 through 15 probability bits')
    denominator = 1 << random_bits
    safe_shift = np.clip(shift, 0, 31)
    whole = np.right_shift(mantissa, safe_shift)
    remainder = mantissa - np.left_shift(whole, safe_shift)
    left = np.left_shift(mantissa, np.clip(random_bits - shift, 0, random_bits))
    right = np.right_shift(mantissa, np.clip(shift - random_bits, 0, 31))
    positive = np.where(shift <= random_bits, left & (denominator - 1), right)
    tail_shift = np.clip(shift - random_bits, 0, 31)
    tail = (shift > random_bits) & ((mantissa & (np.left_shift(1, tail_shift) - 1)) != 0)
    fractional_negative = ((words & 32768) != 0) & (remainder != 0)
    counts = np.where(fractional_negative, denominator - positive - tail, positive)
    lower = np.where((words & 32768) != 0, -whole, whole) - fractional_negative
    assert np.all((counts >= 0) & (counts < denominator))
    return lower.astype(np.int16), counts.astype(np.int16)
