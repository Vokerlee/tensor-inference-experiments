"""Algebraic INT8 scale absorption diagnostics using exact dyadic arithmetic.

This is an offline oracle, not a cheap hardware controller. It preserves the
real encoded coefficients scale*code, not separately rounded FP32 dequantized
values or a specified finite dot-product/retirement order. Positive admission
also does not establish that the resulting common scalar fits binary32.
"""

from fractions import Fraction
from functools import reduce
from math import gcd

import numpy as np


def minimum_lifted_peak(scales, divisors, peaks):
    """Smallest possible symmetric integer peak with an unrestricted scalar.

    Each divisor is the GCD of one atom's actual integer codes, and its peak
    is their maximum absolute value. Zero atoms impose no constraint. The
    caller must compute these summaries from the complete source atoms.
    """
    if (
        not isinstance(scales, np.ndarray) or scales.dtype != np.float32
        or scales.ndim != 1 or not scales.size
        or not isinstance(divisors, np.ndarray) or divisors.dtype.kind not in "iu"
        or not isinstance(peaks, np.ndarray) or peaks.dtype.kind not in "iu"
        or divisors.shape != scales.shape or peaks.shape != scales.shape
        or not np.isfinite(scales).all() or np.any(scales < 0)
        or np.any(peaks > 127) or np.any(peaks < 0)
        or np.any(divisors < 0) or np.any(divisors > peaks)
        or np.any((divisors == 0) != (peaks == 0))
        or np.any((scales == 0) & (peaks != 0))
    ):
        raise ValueError("aligned finite FP32 scales and symmetric INT8 summaries required")
    active = [(Fraction(float(s)), int(d), int(p))
              for s, d, p in zip(scales, divisors, peaks, strict=True) if p]
    if not active:
        return 0
    if any(p % d for _, d, p in active):
        raise ValueError("each code GCD must divide its code peak")
    denominator = max(scale.denominator for scale, _, _ in active)
    integers = [(scale.numerator * (denominator // scale.denominator), divisor, peak)
                for scale, divisor, peak in active]
    quantum = reduce(gcd, (scale * divisor for scale, divisor, _ in integers))
    largest = max(scale * peak for scale, _, peak in integers)
    assert largest % quantum == 0
    return largest // quantum


def contiguous_parts(scales, divisors, peaks):
    """Longest admissible prefixes under one exact scalar per contiguous part.

    This restricted partition model does not bound native local-scale hardware,
    arbitrary reordering, weight-specific coincidences or approximate recoding.
    A zero suffix needs no product; zeros within a part keep their lane positions.
    """
    minimum_lifted_peak(scales, divisors, peaks)
    parts = []
    start = 0
    while start < len(scales) and np.any(peaks[start:]):
        end = start + 1
        while end < len(scales):
            peak = minimum_lifted_peak(scales[start:end + 1], divisors[start:end + 1],
                                       peaks[start:end + 1])
            if peak > 127:
                break
            end += 1
        parts.append((start, end))
        start = end
    return tuple(parts)
