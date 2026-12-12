"""Exact action ceiling for a grouped realized-residual linear observer.

No receiving product is computed. Integer weight summaries and exact source
statistics determine whether the candidate is inside its own reference band.
This is an offline information test, not a native endpoint implementation.
"""

from fractions import Fraction

import numpy as np


def weight_metadata(codes, width=256):
    if codes.ndim != 2 or not np.issubdtype(codes.dtype, np.integer):
        raise ValueError('A matrix of integer weight codes is required')
    if width <= 0 or np.abs(codes.astype(np.int64)).max(initial=0) > 127:
        raise ValueError('Positive width and signed A8 weight codes required')
    sums, deviations, lengths = [], [], []
    for first in range(0, codes.shape[1], width):
        block = codes[:, first:first + width].astype(np.int64)
        n = block.shape[1]
        total = block.sum(axis=1)
        sums.append(total)
        deviations.append(np.abs(n * block - total[:, None]).sum(axis=1))
        lengths.append(n)
    return np.stack(sums, axis=1), np.stack(deviations, axis=1), lengths


def residual_statistics(source, candidate, width=256):
    if source.shape != candidate.shape or source.ndim != 2 or width <= 0:
        raise ValueError('Matching source matrices and a positive width required')
    if not np.isfinite(source).all() or not np.isfinite(candidate).all():
        raise ValueError('Finite source and candidate required')
    result = []
    for x, q in zip(source, candidate, strict=True):
        groups = []
        for first in range(0, len(x), width):
            errors = [Fraction(float(b)) - Fraction(float(a))
                      for a, b in zip(x[first:first + width], q[first:first + width], strict=True)]
            groups.append((sum(errors, Fraction()), min(errors), max(errors)))
        result.append(groups)
    return result


def aligned_intervals(sums, deviations, statistics, exponents, lengths):
    """Store complete exact T/A as integer strings and per-row power-of-two units."""
    if sums.shape != deviations.shape or sums.shape[1] != len(lengths):
        raise ValueError('Matching grouped metadata required')
    if len(exponents) != len(lengths) or any(n <= 0 for n in lengths):
        raise ValueError('Matching scales and positive logical group lengths required')
    shape = (len(statistics), len(sums))
    centers = np.empty(shape, dtype='<U120')
    radii = np.empty(shape, dtype='<U120')
    powers = []
    for row, groups in enumerate(statistics):
        if len(groups) != len(lengths):
            raise ValueError('Complete live residual groups required')
        t, a = [], []
        for (total, minimum, maximum), exponent, n in zip(groups, exponents, lengths, strict=True):
            if maximum < minimum:
                raise ValueError('Ordered residual extrema required')
            scale = Fraction(2) ** int(exponent)
            t.append(total * scale / n)
            a.append((maximum - minimum) * scale / (2 * n))
        denominator = max(v.denominator for v in t + a)
        if denominator & (denominator - 1):
            raise ValueError('This exact alignment requires dyadic logical groups')
        powers.append(denominator.bit_length() - 1)
        ti = [v.numerator * (denominator // v.denominator) for v in t]
        ai = [v.numerator * (denominator // v.denominator) for v in a]
        for output in range(len(sums)):
            center = sum(int(s) * value for s, value in zip(sums[output], ti, strict=True))
            radius = sum(int(d) * value for d, value in zip(deviations[output], ai, strict=True))
            if radius < 0 or max(len(str(center)), len(str(radius))) > 120:
                raise ValueError('Negative or oversized exact descriptor')
            centers[row, output], radii[row, output] = str(center), str(radius)
    return centers, radii, np.array(powers, dtype=np.int32)


def summary(centers, radii):
    opportunity = zero_radius = 0
    best = Fraction()
    unbounded = False
    for t, a in zip(centers.flat, radii.flat, strict=True):
        t, a = abs(int(t)), int(a)
        opportunity += t > a
        zero_radius += a == 0
        if a:
            ratio = Fraction(t, a)
            best = max(best, ratio)
        elif t:
            unbounded = True
    return dict(outputs=centers.size, nonzero_correction_opportunities=opportunity,
                no_action=centers.size - opportunity, zero_radius=zero_radius,
                maximum_abs_center_over_radius='infinite' if unbounded else str(best))
