"""Conservative squared-error intervals using BF16 words and bounded integers."""

import numpy as np


def norm_interval(original_words, restored_words, scale_exponent, fraction_bits):
    if fraction_bits not in (4, 6, 8):
        raise ValueError("four, six or eight fractional error bits required")
    if (original_words.dtype != np.uint16 or restored_words.dtype != np.uint16
            or original_words.shape != restored_words.shape
            or original_words.ndim != 2 or original_words.shape[1] != 128
            or scale_exponent.shape != original_words.shape[:1]):
        raise ValueError("matching128-value BF16 rows and onePOT exponent perrow required")
    limit = 1 << fraction_bits
    endpoints = []
    valid = np.ones(original_words.shape, dtype=bool)
    for words in (original_words, restored_words):
        field = ((words >> 7) & 255).astype(np.int32)
        mantissa = ((words & 127) + np.where(field > 0, 128, 0)).astype(np.int64)
        mantissa = np.where((words >> 15) > 0, -mantissa, mantissa)
        unit = np.where(field > 0, field - 134, -133)
        shift = unit - scale_exponent[:, None] + fraction_bits
        left = mantissa << np.clip(shift, 0, fraction_bits + 6)
        right = np.clip(-shift, 0, 9)
        lower = np.where(shift >= 0, left, mantissa >> right)
        upper = np.where(shift >= 0, left, -((-mantissa) >> right))
        valid &= (field < 255) & ((shift <= fraction_bits + 6) | (mantissa == 0))
        valid &= (np.abs(lower) <= 64 * limit) & (np.abs(upper) <= 64 * limit)
        endpoints.append((lower, upper))
    low = endpoints[1][0] - endpoints[0][1]
    high = endpoints[1][1] - endpoints[0][0]
    lower = np.where((low <= 0) & (high >= 0), 0, np.minimum(np.abs(low), np.abs(high)))
    upper = np.maximum(np.abs(low), np.abs(high))
    same = original_words == restored_words
    lower, upper = np.where(same, 0, lower), np.where(same, 0, upper)
    valid &= upper <= limit
    # Unsafe rows are rejected by the caller; saturation prevents wide sums.
    lower, upper = np.minimum(lower, limit), np.minimum(upper, limit)
    return np.sum(lower * lower, axis=1), np.sum(upper * upper, axis=1), valid.all(axis=1)
