"""Classical coupling laws and support gates for paired activation reuse.

Scalar covariance optima and maximal coupling are established mathematics.
These helpers do not implement a bounded hardware sampler or certify model
quality. Native-vector statistics must not be replaced by scalar match rates.
"""

from fractions import Fraction
from itertools import product

import numpy as np

from control_first_projection import fp8_levels


def bernoulli_joint(p, q, both):
    """All four exact probabilities for fixed Bernoulli marginals."""
    p, q, both = map(Fraction, (p, q, both))
    if not (0 <= p <= 1 and 0 <= q <= 1
            and max(0, p + q - 1) <= both <= min(p, q)):
        raise ValueError("joint probability violates the fixed marginals")
    return {(0, 0): 1 - p - q + both, (0, 1): q - both,
            (1, 0): p - both, (1, 1): both}


def scalar_receipt(base0, base1, p, q, both, coefficients=(3, -2)):
    """Unit-grid code agreement and exact weighted rounding-error MSE."""
    joint = bernoulli_joint(p, q, both)
    p, q = Fraction(p), Fraction(q)
    equal, risk = Fraction(0), Fraction(0)
    a, b = map(Fraction, coefficients)
    for (i, j), probability in joint.items():
        equal += probability * (base0 + i == base1 + j)
        risk += probability * (a * (i - p) + b * (j - q))**2
    return equal, risk


def binary_product_law(probabilities):
    """Exact small-vector oracle; exponential support excludes runtime use."""
    probabilities = tuple(map(Fraction, probabilities))
    if len(probabilities) > 12 or any(not 0 <= p <= 1 for p in probabilities):
        raise ValueError("at most twelve probabilities in [0,1]")
    law = {}
    for bits in product((0, 1), repeat=len(probabilities)):
        mass = Fraction(1)
        for bit, probability in zip(bits, probabilities, strict=True):
            mass *= probability if bit else 1 - probability
        law[bits] = mass
    return law


def fp8_brackets(values, scale):
    """Finite signed E4M3FN codes and numerical upward probabilities.

    Positive support is determined by exact comparisons of represented source
    values on a power-of-two grid. Probability arithmetic is float64, not a
    finite-RNG or outward-rounded probability certificate. Clamp interior
    probabilities away from endpoints to preserve their strictly positive
    support when subtraction loses a very small gap.
    """
    positive = fp8_levels()
    levels = np.concatenate((-positive[1:][::-1], positive))
    scaled = values / scale
    if not np.all(np.isfinite(scaled)) or np.any(np.abs(scaled) > 448):
        raise ValueError("finite containing scale required")
    right = np.searchsorted(levels, scaled)
    exact = levels[right] == scaled
    left = np.where(exact, right, right - 1)
    # Exact values have a singleton support; the second atom carries zero mass.
    gap = levels[right] - levels[left]
    probability = np.divide(scaled - levels[left], gap,
                            out=np.zeros_like(scaled), where=gap > 0)
    interior = ~exact
    probability[interior] = np.clip(probability[interior],
                                    np.nextafter(0., 1.), np.nextafter(1., 0.))
    # RNE tie parity uses the encoding significand, not the signed sorted index.
    distances = scaled - levels[left]
    choose_right = (distances > gap / 2) | ((distances == gap / 2) & ((np.abs(right - 126) & 1) == 0))
    nearest = np.where(choose_right, right, left)
    return left.astype(np.int16), right.astype(np.int16), probability, nearest.astype(np.int16)


def containing_scales(source, *, shared):
    """Source shape [branch=2, row, Kgroup, lane], one scale per Kgroup."""
    maximum = np.max(np.abs(source), axis=-1, keepdims=True)
    if shared:
        maximum = np.max(maximum, axis=0, keepdims=True)
    return np.exp2(np.ceil(np.log2(np.where(maximum > 0, maximum / 448, 1))))


def pair_statistics(source, *, shared):
    """Numerical product-law bounds and exact support-only opportunity gate.

    A disjoint positive support at one lane prevents whole-vector agreement
    under ANY coupling with these scalar supports. Forced-support and affinity
    products additionally require independent coordinates in each marginal
    branch law. Their numerical values are diagnostics, not formal certificates.
    """
    if source.ndim != 4 or source.shape[0] != 2 or source.shape[-1] != 256:
        raise ValueError("two aligned branches with native K256 vectors required")
    lo, hi, probability, nearest = fp8_brackets(source, containing_scales(source, shared=shared))
    p, q = probability
    common_both = np.minimum(p, q)
    common_joint = {(0, 0): 1 - np.maximum(p, q), (0, 1): np.maximum(q - p, 0),
                    (1, 0): np.maximum(p - q, 0), (1, 1): common_both}
    scalar_max, affinity, common = (np.zeros_like(p) for _ in range(3))
    valid0, valid1 = np.zeros_like(p), np.zeros_like(p)
    for i, index0 in enumerate((lo[0], hi[0])):
        mass0 = p if i else 1 - p
        valid = np.zeros_like(p, dtype=bool)
        for j, index1 in enumerate((lo[1], hi[1])):
            mass1 = q if j else 1 - q
            matches = (index0 == index1) & (mass0 > 0) & (mass1 > 0)
            scalar_max += np.where(matches, np.minimum(mass0, mass1), 0)
            affinity += np.where(matches, np.sqrt(mass0) * np.sqrt(mass1), 0)
            common += np.where(matches, common_joint[i, j], 0)
            valid |= matches
        valid0 += np.where(valid, mass0, 0)
    for j, index1 in enumerate((lo[1], hi[1])):
        mass1 = q if j else 1 - q
        valid = ((index1 == lo[0]) & (1 - p > 0)) | ((index1 == hi[0]) & (p > 0))
        valid1 += np.where(valid, mass1, 0)

    def log_product(values):
        with np.errstate(divide="ignore"):
            return np.sum(np.log(np.clip(values, 0, 1)), axis=-1)

    disjoint = np.sum(scalar_max == 0, axis=-1)
    bound_log = np.minimum.reduce([log_product(valid0), log_product(valid1), log_product(affinity)])
    # Strictly positive subnormal floor keeps tiny numerical bounds distinct
    # from the exact zero established by disjoint supports.
    upper = np.exp(np.maximum(bound_log, np.log(np.nextafter(0., 1.))))
    upper = np.where(disjoint > 0, 0, upper)
    return dict(rne_equal=np.all(nearest[0] == nearest[1], axis=-1),
                disjoint_lanes=disjoint.astype(np.uint16),
                support_possible=disjoint == 0,
                log_support0=log_product(valid0), log_support1=log_product(valid1),
                log_affinity=log_product(affinity), log_scalar_max=log_product(scalar_max),
                log_common=log_product(common), product_law_upper=upper,
                scalar_max_match=np.mean(scalar_max, axis=-1),
                common_scalar_match=np.mean(common, axis=-1))
