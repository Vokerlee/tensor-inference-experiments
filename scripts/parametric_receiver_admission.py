"""Exact receiver-parameter coverage for a fixed menu of finite outputs."""

from fractions import Fraction
from itertools import combinations, product


def sign(value):
    return (value > 0) - (value < 0)


def radical_sign(offset, weight, radicand):
    """Sign of offset + weight*sqrt(radicand), without rounding a root."""
    if not weight or not radicand:
        return sign(offset)
    if not offset or sign(offset) == sign(weight):
        return sign(weight)
    return sign(offset) * sign(offset**2 - weight**2 * radicand)


def rational_point(value):
    value = Fraction(value)
    return value.numerator, 0, 0, value.denominator


def value_sign(coefficients, point):
    a, b, c = coefficients
    p, q, d, s = point
    return radical_sign(a * (p * p + q * q * d) + b * p * s + c * s * s,
                         q * (2 * a * p + b * s), d)


def roots(coefficients):
    a, b, c = coefficients
    if not a:
        return (rational_point(Fraction(-c, b)),) if b else ()
    delta = b * b - 4 * a * c
    if delta < 0:
        return ()
    if not delta:
        return (rational_point(Fraction(-b, 2 * a)),)
    return tuple((-b * sign(a), direction, delta, 2 * abs(a)) for direction in (-1, 1))


def contained(point, low, high):
    return all(value_sign((0, direction * bound.denominator, -direction * bound.numerator), point) >= 0
               for direction, bound in ((1, low), (-1, high)))


def witness_points(quadratics, low, high):
    """Check all possible maxima of the pointwise lower envelope."""
    critical = [rational_point(low), rational_point(high)]
    for a, b, _ in quadratics:
        if a < 0:
            critical.append(rational_point(Fraction(-b, 2 * a)))
    for left, right in combinations(quadratics, 2):
        critical.extend(roots(tuple(u - v for u, v in zip(left, right, strict=True))))
    return set(point for point in critical if contained(point, low, high))


def covered(quadratics, low, high, strict=False):
    """Does every real parameter allow at least one quadratic in the menu?"""
    low, high = map(Fraction, (low, high))
    assert low <= high
    threshold = -1 if strict else 0
    return bool(quadratics) and all(any(value_sign(row, point) <= threshold for row in quadratics)
                                    for point in witness_points(quadratics, low, high))


def budget_coefficients(reference, error, denominator):
    return tuple(denominator**2 * e - r for r, e in zip(reference, error, strict=True))


def minimum_deadlines(menu, low, high):
    """Cost for committing before the parameter and with exact parameter knowledge."""
    ordered = sorted(menu)
    early = next((stamp for stamp, budget in ordered if covered((budget,), low, high)), None)
    late = next((stamp for stamp, _ in ordered
                 if covered(tuple(budget for time, budget in ordered if time <= stamp), low, high)), None)
    assert early is None or (late is not None and late <= early)
    return early, late


def pair_gram(values, stride):
    """Exact Gram coefficients of left + t * right on disjoint pairs."""
    assert stride > 0 and len(values) % (2 * stride) == 0
    left2 = right2 = interaction = 0
    for start in range(0, len(values), 2 * stride):
        for i in range(start, start + stride):
            left, right = values[i], values[i + stride]
            left2 += left * left
            right2 += right * right
            interaction += left * right
    return right2, 2 * interaction, left2


def common_integer_lattice(vectors):
    """Recover the exact integer lattice of finite binary input data."""
    ratios = [tuple(x.as_integer_ratio() for x in vector) for vector in vectors]
    largest = max(d for vector in ratios for _, d in vector)
    assert largest & (largest - 1) == 0
    return [[a * (largest // d) for a, d in vector] for vector in ratios]


def controls():
    # Endpoint passes can hide a relative-error failure at the interior.
    # Reference [1, 1-t], error [sqrt(2)/2, 0], under epsilon^2 = 1/3
    # gives an equivalent integer budget -2*(t-1)^2+1.
    interior = (-2, 4, -1)
    assert covered((interior,), 0, 0) and covered((interior,), 2, 2)
    assert not covered((interior,), 0, 2)
    # Opposite cross terms, same trace of the error Gram, and a wide fallback.
    reference = (1, 0, 1)
    first = budget_coefficients(reference, (1, 2, 1), 1)
    second = budget_coefficients(reference, (1, -2, 1), 1)
    assert minimum_deadlines(((10, first), (12, second), (15, (0, 0, -1))), -1, 1) == (15, 12)
    # The envelope maximum is at an irrational intersection of two
    # increasing/decreasing budgets near sqrt(2). Neither endpoint witnesses it.
    assert not covered(((1, 0, -1), (-1, 0, 3)), 0, 2)
    assert covered(((1, 0, -2), (-1, 0, 2)), 0, 2)
    assert not covered(((1, 0, -2), (-1, 0, 2)), 0, 2, strict=True)
    tested = 6

    curves = tuple(product(range(-2, 3), repeat=3))
    grid = tuple(rational_point(Fraction(i, 8)) for i in range(-8, 9))
    for first in curves:
        for second in curves[::7]:
            pair = first, second
            exact = covered(pair, -1, 1)
            if exact:
                assert all(min(value_sign(row, point) for row in pair) <= 0 for point in grid)
            assert exact == covered(tuple(tuple(-q if i == 1 else q for i, q in enumerate(row))
                                          for row in pair), -1, 1)
            assert exact == covered(tuple(tuple(3 * q for q in row) for row in pair), -1, 1)
            tested += 1
    # The reduction's integer values must match independent explicit projections.
    for values in product(range(-1, 2), repeat=4):
        for stride, t in product((1, 2), range(-2, 3)):
            coeffs = pair_gram(values, stride)
            proj = [values[i] + t * values[i + stride] for i in range(4) if (i // stride) % 2 == 0]
            assert sum(v * v for v in proj) == sum(value * t**p for p, value in enumerate(reversed(coeffs)))
            tested += 1
    assert common_integer_lattice(((0.5, 0.125), (-1.0,))) == [[4, 1], [-8]]
    return tested + 1
