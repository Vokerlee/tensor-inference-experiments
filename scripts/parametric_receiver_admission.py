"""Exact receiver-parameter coverage for a fixed menu of finite outputs."""

from fractions import Fraction
from functools import cmp_to_key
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


def compare_points(left, right):
    """Compare two roots that can have different integer radicands."""
    p, q, d, s = left
    r, u, e, v = right
    offset, weight, other = p * v - r * s, q * v, -u * s
    first = radical_sign(offset, weight, d)
    second = sign(other) if e else 0
    if not first or not second or first == second:
        return sign(first + second)
    return first * radical_sign(offset**2 + weight**2 * d - other**2 * e, 2 * offset * weight, d)


def witness_points(quadratics, low, high):
    """Check all possible maxima of the pointwise lower envelope."""
    critical = [low, high]
    for a, b, _ in quadratics:
        if a < 0:
            critical.append(rational_point(Fraction(-b, 2 * a)))
    for left, right in combinations(quadratics, 2):
        critical.extend(roots(tuple(u - v for u, v in zip(left, right, strict=True))))
    return set(point for point in critical if compare_points(low, point) <= 0 <= compare_points(high, point))


def covered_between(quadratics, low, high, strict=False):
    threshold = -1 if strict else 0
    return bool(quadratics) and all(any(value_sign(row, point) <= threshold for row in quadratics)
                                    for point in witness_points(quadratics, low, high))


def covered(quadratics, low, high, strict=False):
    """Does every real parameter allow at least one quadratic in the menu?"""
    low, high = map(rational_point, (low, high))
    assert compare_points(low, high) <= 0
    return covered_between(quadratics, low, high, strict)


def minimum_bins(quadratics, low, high):
    """Cover the interval using the fewest adjacent hint bins with fixed modes."""
    low, high = map(rational_point, (low, high))
    assert compare_points(low, high) < 0
    boundaries = {high}
    for curve in quadratics:
        boundaries.update(point for point in roots(curve)
                          if compare_points(low, point) < 0 <= compare_points(high, point))
    targets = sorted(boundaries, key=cmp_to_key(compare_points), reverse=True)
    bins = 0
    current = low
    while compare_points(current, high) < 0:
        edge = next((point for point in targets if compare_points(current, point) < 0
                     and any(covered_between((curve,), current, point) for curve in quadratics)), None)
        if edge is None:
            return None
        current = edge
        bins += 1
    return bins


def bin_deadline(menu, maximum_bins, low, high):
    for deadline in sorted({stamp for stamp, _ in menu}):
        possible = tuple(curve for stamp, curve in menu if stamp <= deadline)
        count = minimum_bins(possible, low, high)
        if count is not None and count <= maximum_bins:
            return deadline
    return None


def tolerance_resolution(reference, errors, bits=42):
    """Bracket the best robust squared tolerance in units of 2**-bits."""
    values = tuple(errors.values())
    assert values
    scale = 1 << bits

    def budgets_at(limit):
        return tuple(tuple(scale * e - limit * r for e, r in zip(error, reference, strict=True))
                     for error in values)

    def bracket(late):
        def admitted(limit):
            budgets = budgets_at(limit)
            if late:
                return covered(budgets, -1, 1)
            return any(covered((budget,), -1, 1) for budget in budgets)

        if admitted(0):
            return 0, 0
        low, high = 0, scale
        while not admitted(high):
            high *= 2
        while high - low > 1:
            middle = (low + high) // 2
            if admitted(middle):
                high = middle
            else:
                low = middle
        return low, high

    dominant = [mode for mode, error in errors.items()
                if all(covered((tuple(a - b for a, b in zip(error, other, strict=True)),), -1, 1)
                       for other in values)]
    early, late = bracket(False), bracket(True)
    assert late[1] <= early[1]
    if dominant:
        assert early == late
    if len(errors) == 1:
        assert dominant
    result = dict(bits=bits, early=early, late=late, pointwise_dominant=dominant)
    if late[1] < early[0]:
        middle = (late[1] + early[0]) // 2
        budgets = budgets_at(middle)
        bins = minimum_bins(budgets, -1, 1)
        sign_hint = all(any(covered((budget,), low, high) for budget in budgets)
                        for low, high in ((-1, 0), (0, 1)))
        assert bins is not None and bins >= 2
        assert not sign_hint or bins == 2
        result["band_witness"] = dict(squared_tolerance=middle, minimum_bins=bins, sign_hint=sign_hint)
    return result


def faster_grid_count(menu, deadline, samples=65):
    """Count sign-off wins on a diagnostic uniform coefficient grid."""
    if deadline is None:
        return None
    faster = [budget for time, budget in menu if time < deadline]
    if not faster:
        return 0
    return sum(any(value_sign(budget, rational_point(Fraction(2 * i - samples + 1, samples - 1))) <= 0
                   for budget in faster) for i in range(samples))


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


def controls(extended=False):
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
    if extended:
        # Complementary modes meet at a late, nonzero threshold. A sign hint
        # alone cannot represent this exact partition of the coefficient range.
        shifted = (0, 3, -1), (0, -3, 1)
        assert minimum_bins(shifted, -1, 1) == 2
        assert not any(covered((curve,), 0, 1) for curve in shifted)
        gap_free = (0, 1, -3), (0, -1, 3)
        assert minimum_bins(gap_free, 0, 4) == 2
        outside = (-1, 0, 2)
        inside = (1, 0, -2)
        assert minimum_bins((outside, inside), -2, 2) == 3
        assert minimum_bins(((1, 0, -1), (-1, 0, 3)), 0, 2) is None
        assert compare_points(roots((1, 0, -2))[1], roots((1, 0, -3))[1]) < 0
        assert compare_points(roots((1, 0, -2))[1], roots((2, 0, -4))[1]) == 0
        for first in curves[::9]:
            for second in curves[::13]:
                pair = first, second
                counts = minimum_bins(pair, -1, 1)
                assert (counts is not None) == covered(pair, -1, 1)
                assert (counts == 1) == any(covered((curve,), -1, 1) for curve in pair)
                tested += 1
        reference = (1, 0, 1)
        matched = tolerance_resolution(reference, {"a": (1, 2, 1), "b": (1, -2, 1)}, bits=8)
        assert matched == dict(bits=8, early=(511, 512), late=(255, 256), pointwise_dominant=[],
                               band_witness=dict(squared_tolerance=383, minimum_bins=2, sign_hint=True))
        assert faster_grid_count(((10, (0, 2, 0)), (12, (0, 0, -1))), 12, samples=5) == 3
        tested += 9
    assert common_integer_lattice(((0.5, 0.125), (-1.0,))) == [[4, 1], [-8]]
    return tested + 1
