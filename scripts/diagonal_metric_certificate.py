"""Exact dyadic witnesses for a classical necessary diagonal-condition bound.

For G = W.T W positive definite, any vector t gives
(G^-1)[i,i] >= 2*t[i] - ||W*t||^2. The product G[i,i]*(G^-1)[i,i]
is invariant under positive diagonal congruence. Kantorovich then implies
kappa(W D^-1/2) >= sqrt(h) + sqrt(h-1), h >= 1.
A singular W has no finite full-source condition number instead. Thus no
positive-definiteness or inverse-accuracy certificate is needed to exclude
a finite condition target. The computation concerns the exact real dyadic
W8 matrix, not finite device accumulation or quantizer-constrained pairs.
"""

from fractions import Fraction
import math

import numpy as np


TARGETS = (2, 4, 8, 16, 32, 64, 128, 256, 1024, 4096)


def power_two(exponent):
    return Fraction(2 ** exponent) if exponent >= 0 else Fraction(1, 2 ** -exponent)


def rational_record(value):
    return dict(numerator=str(value.numerator), denominator=str(value.denominator))


def quantize_witness(vector):
    maximum = float(np.abs(vector).max())
    if maximum == 0 or not math.isfinite(maximum):
        raise ValueError("A finite nonzero witness is required")
    exponent = math.frexp(maximum)[1] - 30
    codes = np.rint(np.ldexp(vector, -exponent)).astype(np.int64)
    if max(abs(int(c)) for c in codes) > 2**30:
        raise ValueError("Witness exceeds its signed fixed-point bound")
    return codes, exponent


def aligned_weight_codes(weight, exponents):
    exponent = min(exponents)
    aligned = np.ldexp(weight, -exponent)
    if not np.isfinite(aligned).all() or np.abs(aligned).max() >= 2**62:
        raise ValueError("Weight alignment exceeds the bounded integer domain")
    codes = np.rint(aligned).astype(np.int64)
    if not np.array_equal(np.ldexp(codes.astype(np.float64), exponent), weight):
        raise ValueError("An exact common dyadic weight lattice is required")
    return codes, exponent


def exact_witness(weight_codes, weight_exponent, vector_codes, vector_exponent, index):
    """Use int64 only after an all-prefix absolute bound rules out overflow."""
    if (weight_codes.dtype != np.int64 or vector_codes.dtype != np.int64
            or weight_codes.ndim != 2 or vector_codes.shape != (weight_codes.shape[1],)
            or not 0 <= index < weight_codes.shape[1]):
        raise ValueError("Matching signed integer matrix/vector and coordinate required")
    maximum = max(abs(int(x)) for x in weight_codes.ravel())
    absolute_bound = maximum * sum(abs(int(c)) for c in vector_codes)
    if absolute_bound > 2**63 - 1:
        raise ValueError("Integer dot product could overflow")
    products = weight_codes @ vector_codes
    column_energy = sum(int(c)**2 for c in weight_codes[:, index])
    product_energy = sum(int(c)**2 for c in products)
    diagonal = column_energy * power_two(2 * weight_exponent)
    variational = (2 * int(vector_codes[index]) * power_two(vector_exponent)
                   - product_energy * power_two(2 * (weight_exponent + vector_exponent)))
    raw = diagonal * variational
    lower = max(Fraction(1), raw)
    excluded = [target for target in TARGETS
                if lower > Fraction((target * target + 1)**2, 4 * target * target)]
    return dict(
        coordinate=index, weight_exponent=weight_exponent,
        vector_exponent=vector_exponent, vector_codes=vector_codes.tolist(),
        absolute_dot_bound=str(absolute_bound),
        column_integer_energy=str(column_energy), product_integer_energy=str(product_energy),
        raw_h=rational_record(raw), lower_h=rational_record(lower),
        condition_lower_display=math.sqrt(float(lower)) + math.sqrt(float(lower - 1)),
        exactly_excluded_condition_targets=excluded,
    ), products
