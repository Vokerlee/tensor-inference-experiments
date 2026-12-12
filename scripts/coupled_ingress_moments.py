"""Known adjacent-pair CoSR law and a receiver-only gain ceiling.

Moment calculations are offline diagnostics, not proposed runtime observers.
Only the prepared correlation sign is needed by the paired ingress quantizer.
"""

from fractions import Fraction
from math import isqrt

import numpy as np


P = 256


def pair_metadata(weight, exponents):
    n, k = weight.shape
    if k % 2 or len(exponents) != (k + 255) // 256:
        raise ValueError('Even logical widths and complete K256 exponents required')
    codes = np.empty(weight.shape, dtype=np.int64)
    for g, first in enumerate(range(0, k, 256)):
        block = np.ldexp(weight[:, first:first + 256], -int(exponents[g]))
        if not np.isfinite(block).all() or np.any(block != np.rint(block)) or np.abs(block).max(initial=0) > 127:
            raise ValueError('Exact fixed W8 codes required')
        codes[:, first:first + 256] = block.astype(np.int64)
    left, right = codes[:, ::2], codes[:, 1::2]
    gram = np.stack(((left * left).sum(axis=0), (right * right).sum(axis=0),
                     (left * right).sum(axis=0)), axis=1)
    pair_exponents = np.repeat(np.asarray(exponents), 128)[:k // 2]
    physical = np.ldexp(gram.astype(float), 2 * pair_exponents[:, None])
    diagonal = physical[:, :2].reshape(-1)
    maximum_squared, upper = Fraction(), 0
    for d, e, c in gram:
        d, e, c = int(d), int(e), int(c)
        if not d * e:
            assert c == 0
            continue
        assert c * c <= d * e
        maximum_squared = max(maximum_squared, Fraction(c * c, d * e))
        numerator = P * P * c * c
        j = isqrt(numerator // (d * e))
        j += j * j * d * e < numerator
        upper = max(upper, j)
    return dict(gram_codes=gram, pair_exponents=pair_exponents, diagonal=diagonal,
                cross=physical[:, 2], maximum_correlation_squared=str(maximum_squared),
                correlation_upper_q256=upper, outputs=n)


def variances(counts, exponents, metadata):
    if counts.ndim != 2 or counts.shape[1] % 2 or np.any((counts < 0) | (counts >= P)):
        raise ValueError('Valid finite counts at an even logical width required')
    scales = np.exp2(np.repeat(exponents, 256, axis=1)[:, :counts.shape[1]])
    k = counts.astype(np.int64)
    independent = (metadata['diagonal'][None] * scales**2 * k * (P - k) / P**2).sum(axis=1)
    a, b = k[:, ::2], k[:, 1::2]
    joint = np.where(metadata['cross'][None] >= 0, np.maximum(0, a + b - P), np.minimum(a, b))
    covariance_numerators = P * joint - a * b
    correction = (2 * metadata['cross'][None] * scales[:, ::2]**2 * covariance_numerators / P**2).sum(axis=1)
    coupled = independent + correction
    if np.any(coupled < 0) or np.any(correction > 0) or not np.isfinite(coupled).all():
        raise ValueError('Invalid pair variance; no clipping or threshold relaxation')
    lower = independent * (1 - metadata['correlation_upper_q256'] / P)
    if np.any(coupled + 1e-12 * independent < lower):
        raise ValueError('Receiver-only gain ceiling violated')
    return independent, coupled, lower
