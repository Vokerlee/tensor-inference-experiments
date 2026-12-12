"""Exact specification of a prepared-statistic bilinear bias correction.

Fraction arithmetic is an offline oracle. Only grouped statistics and fixed
coefficient intervals describe the proposed online path; no receiving product
is added there. Native rounding and practical benefit are separate obligations.
"""

from fractions import Fraction
from itertools import product
import math


def grouped_metadata(weights, groups):
    result = []
    for group in groups:
        total = sum(weights[i] for i in group)
        center = Fraction(total, len(group))
        deviation = sum(abs(weights[i] - center) for i in group)
        result.append((total, deviation))
    return result


def grouped_interval(metadata, values, groups):
    center = radius = Fraction(0)
    for (total, deviation), group in zip(metadata, groups, strict=True):
        members = [values[i] for i in group]
        center += total * sum(members) / len(members)
        radius += deviation * (max(members) - min(members)) / 2
    return center, radius


def product_radius(left, right):
    x, rx = left
    y, ry = right
    return abs(x) * ry + abs(y) * rx + rx * ry


def shrink(center, radius):
    if radius < 0:
        raise ValueError('Nonnegative interval radius required')
    if abs(center) <= radius:
        return Fraction(0)
    return (1 if center > 0 else -1) * (abs(center) - radius)


def source_law(source, resolution=4, *, rounding='finite_sr'):
    if resolution < 1:
        raise ValueError('Positive finite probability resolution required')
    if rounding not in ('finite_sr', 'rne'):
        raise ValueError('Only finite SR or deterministic nearest rounding supported')
    floors, numerators, beta, variance, moments = [], [], [], [], []
    for x in source:
        lower = math.floor(x)
        probability_numerator = (round(x) - lower) * resolution if rounding == 'rne' else math.floor((x - lower) * resolution)
        probability = Fraction(probability_numerator, resolution)
        floors.append(lower)
        numerators.append(probability_numerator)
        beta.append(lower + probability - x)
        variance.append(probability * (1 - probability))
        moments.append([(1 - probability) * lower ** power + probability * (lower + 1) ** power
                        for power in range(5)])
    return floors, numerators, beta, variance, moments


def analytic_product_moments(u, v, moments):
    """Offline quadratic-polynomial moments, not a runtime auxiliary GEMM."""
    dimension = len(u)
    polynomial = []
    for i in range(dimension):
        for j in range(i, dimension):
            coefficient = u[i] * v[j] if i == j else u[i] * v[j] + u[j] * v[i]
            if coefficient:
                powers = tuple(int(k == i) + int(k == j) for k in range(dimension))
                polynomial.append((coefficient, powers))

    def expectation(powers):
        value = Fraction(1)
        for coordinate, power in enumerate(powers):
            value *= moments[coordinate][power]
        return value

    mean = sum((coefficient * expectation(powers) for coefficient, powers in polynomial), Fraction(0))
    second = sum((a * b * expectation(tuple(x + y for x, y in zip(pa, pb, strict=True)))
                  for a, pa in polynomial for b, pb in polynomial), Fraction(0))
    return mean, second


def linear_moments(weights, moments):
    mean = sum((w * m[1] for w, m in zip(weights, moments, strict=True)), Fraction(0))
    variance = sum((w * w * (m[2] - m[1] ** 2) for w, m in zip(weights, moments, strict=True)), Fraction(0))
    return mean, variance + mean * mean


def correction_intervals(source, u, v, beta, variance, groups):
    covariance_metadata = grouped_metadata([a * b for a, b in zip(u, v, strict=True)], groups)
    u_metadata, v_metadata = [grouped_metadata(w, groups) for w in (u, v)]
    cov = grouped_interval(covariance_metadata, variance, groups)
    ux, vx = [grouped_interval(metadata, source, groups) for metadata in (u_metadata, v_metadata)]
    ub, vb = [grouped_interval(metadata, beta, groups) for metadata in (u_metadata, v_metadata)]
    full_center = cov[0] + ux[0] * vb[0] + vx[0] * ub[0] + ub[0] * vb[0]
    full_radius = cov[1] + product_radius(ux, vb) + product_radius(vx, ub) + product_radius(ub, vb)
    return dict(covariance=cov, full=(full_center, full_radius),
                metadata=dict(c=covariance_metadata, u=u_metadata, v=v_metadata))


def evaluate(source, u, v, groups, *, rounding='finite_sr'):
    source = tuple(map(Fraction, source))
    if not source or len(u) != len(source) or len(v) != len(source):
        raise ValueError('Nonempty compatible source and receiving rows required')
    if sorted(i for group in groups for i in group) != list(range(len(source))) or any(not group for group in groups):
        raise ValueError('Groups must partition the source coordinates')
    floors, numerators, beta, variance, moments = source_law(source, rounding=rounding)
    intervals = correction_intervals(source, u, v, beta, variance, groups)
    reference = sum(a * x for a, x in zip(u, source, strict=True)) * sum(b * x for b, x in zip(v, source, strict=True))
    mean, second = analytic_product_moments(u, v, moments)
    bias = mean - reference
    mse = second - 2 * reference * mean + reference ** 2
    cov, full = intervals['covariance'], intervals['full']
    ac, af = shrink(*cov), shrink(*full)

    def corrected_mse(shift):
        return mse - 2 * shift * bias + shift * shift

    nearest = [round(x) for x in source]
    nearest_output = sum(a * x for a, x in zip(u, nearest, strict=True)) * sum(b * x for b, x in zip(v, nearest, strict=True))
    mu, su = linear_moments(u, moments)
    mv, sv = linear_moments(v, moments)
    errors = dict(uncorrected=mse, rne=(nearest_output - reference) ** 2,
        covariance_guard=corrected_mse(ac), full_guard=corrected_mse(af),
        unguarded_covariance=corrected_mse(cov[0]), unguarded_full=corrected_mse(full[0]),
        exact_bias_oracle=corrected_mse(bias), independent_branches=su * sv - 2 * reference * mu * mv + reference ** 2)
    assert abs(bias - full[0]) <= full[1]
    assert errors['full_guard'] <= mse - af * af
    if not any(beta):
        assert abs(bias - cov[0]) <= cov[1]
        assert errors['covariance_guard'] <= mse - ac * ac
    assert all(value >= 0 for value in errors.values())
    return dict(source=list(source), u=list(u), v=list(v), groups=[list(g) for g in groups],
        floors=floors, probability_numerators=numerators, beta=beta, variance=variance,
        source_centered=not any(beta), reference=reference, mean=mean, bias=bias,
        covariance_interval=cov, full_interval=full, covariance_shift=ac, full_shift=af,
        metadata=intervals['metadata'], mse=errors)


def cases():
    rows = list(product((-1, 0, 1), repeat=2))
    groups = (((0, 1),), ((0,), (1,)))
    for source in product([Fraction(i, 4) for i in range(-3, 4)], repeat=2):
        for u, v in product(rows, repeat=2):
            for grouping in groups:
                yield 'quarter_exhaustive', source, u, v, grouping
    receivers = (((1, 0), (1, 0)), ((1, 1), (1, -1)), ((1, -1), (1, -1)))
    for source in product([Fraction(i, 16) for i in range(-12, 13)], repeat=2):
        for u, v in receivers:
            for grouping in groups:
                yield 'sixteenth_controls', source, u, v, grouping
    for x in [Fraction(i, 16) for i in range(-12, 13)]:
        for u, v in product((-1, 0, 1), repeat=2):
            yield 'scalar_finite_bias', (x,), (u,), (v,), ((0,),)
