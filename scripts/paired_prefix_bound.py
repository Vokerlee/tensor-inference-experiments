"""Guarantee relative error using a useful partial result and a signed tail."""

from fractions import Fraction
from itertools import product
from math import comb

from parametric_receiver_admission import covered


def trim(values):
    end = len(values)
    while end and not values[end - 1]:
        end -= 1
    return tuple(values[:end])


def at(poly, x):
    value = 0
    for coefficient in reversed(poly):
        value = value * x + coefficient
    return value


def derivative(poly):
    return tuple(i * c for i, c in enumerate(poly) if i)


def divide(left, right):
    """Polynomial division in ascending coefficient order over the rationals."""
    assert right
    rest = list(map(Fraction, left))
    quotient = [Fraction(0)] * max(0, len(rest) - len(right) + 1)
    while len(rest) >= len(right):
        shift = len(rest) - len(right)
        coefficient = rest[-1] / right[-1]
        quotient[shift] = coefficient
        for i, value in enumerate(right):
            rest[shift + i] -= coefficient * value
        rest = list(trim(rest))
    return trim(quotient), tuple(rest)


def divide_exact(left, right):
    quotient, rest = divide(left, right)
    assert not rest
    return quotient


def gcd(left, right):
    while right:
        left, right = right, divide(left, right)[1]
    return tuple(Fraction(value) / left[-1] for value in left) if left else ()


def variation(chain, point):
    values = [value for poly in chain if (value := at(poly, point))]
    return sum(a * b < 0 for a, b in zip(values, values[1:]))


def has_open_root(squarefree, low, high):
    remaining = squarefree
    for point in (low, high):
        if not at(remaining, point):
            remaining = divide_exact(remaining, (-point, Fraction(1)))
    if len(remaining) < 2:
        return False
    chain = [remaining, derivative(remaining)]
    while result := divide(*chain[-2:])[1]:
        chain.append(tuple(-x for x in result))
    return variation(chain, low) > variation(chain, high)


def nonnegative(poly, low, high):
    """Exact nonnegativity on a closed rational interval."""
    poly = trim(poly)
    low, high = map(Fraction, (low, high))
    assert low <= high
    if not poly or low == high:
        return at(poly, low) >= 0
    # The first nonzero translated coefficient gives the sign immediately
    # to the right of low, including when low is a root.
    for j in range(len(poly)):
        term = sum(poly[i] * comb(i, j) * low**(i - j) for i in range(j, len(poly)))
        if term:
            if term < 0:
                return False
            break
    if len(poly) == 1:
        return True

    repeated = gcd(poly, derivative(poly))
    distinct = divide_exact(poly, repeated)
    odd = True
    while len(distinct) > 1:
        next_distinct = gcd(distinct, repeated)
        factor = divide_exact(distinct, next_distinct)
        if odd and len(factor) > 1 and has_open_root(factor, low, high):
            return False
        distinct = next_distinct
        repeated = divide_exact(repeated, next_distinct)
        odd = not odd
    return True


def multiply(left, right):
    terms = [0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            terms[i + j] += a * b
    return tuple(terms)


def subtract(left, right):
    return tuple(a - b for a, b in zip(left, right, strict=True))


def scaled(poly, coefficient):
    return tuple(coefficient * value for value in poly)


def add(left, right):
    return tuple(a + b for a, b in zip(left, right, strict=True))


def prefix_encloses(anchor, tail, error, denominator, low, high):
    """Check sqrt(anchor) >= sqrt(tail) + denominator*sqrt(error) on an interval.

    Input quadratics are nonnegative squared-norm bounds, in descending
    order as in parametric_receiver_admission. The two polynomial tests
    are equivalent to this sufficient triangle inequality.
    """
    pressure = scaled(error, denominator**2)
    slack = subtract(subtract(anchor, tail), pressure)
    if not covered((scaled(slack, -1),), low, high):
        return False
    quartic = subtract(multiply(slack, slack), scaled(multiply(tail, pressure), 4))
    return nonnegative(tuple(reversed(quartic)), low, high)



def nonnegative_unit_quadratic(terms):
    """Check a descending integer quadratic on [0,1] without division."""
    a, b, c = terms
    if c < 0 or a + b + c < 0:
        return False
    if a > 0 and -2 * a < b < 0:
        return 4 * a * c >= b * b
    return True



def guarded_unit_quadratic(terms, payload_bits):
    """Round coefficients outward before the unit-interval test."""
    if payload_bits is None:
        return nonnegative_unit_quadratic(terms)
    assert payload_bits >= 2
    shift = max(0, max(map(abs, terms)).bit_length() - payload_bits + 1)
    reduced = tuple(value >> shift for value in terms)
    assert all(-(1 << (payload_bits - 1)) <= value < 1 << (payload_bits - 1) for value in reduced)
    return nonnegative_unit_quadratic(reduced)

def prefix_dyadic(anchor, tail, error, divisor, low, high, inverse_theta=4, payload_bits=None):
    """Fixed theta=1/inverse_theta suffices with integer quadratic comparisons."""
    assert (low, high) in ((-1, 1), (-1, 0), (0, 1))
    d = inverse_theta
    slack = subtract(subtract(scaled(anchor, d), scaled(tail, d + 1)),
                     scaled(error, d * (d + 1) * divisor**2))
    if high > 0 and not guarded_unit_quadratic(slack, payload_bits):
        return False
    return low >= 0 or guarded_unit_quadratic((slack[0], -slack[1], slack[2]), payload_bits)

def pair_energy(left, right):
    aa, ab, bb = 0, 0, 0
    for a, b in zip(left, right, strict=True):
        aa += a * a
        ab += a * b
        bb += b * b
    return bb, 2 * ab, aa


def controls():
    assert nonnegative((0, 0, 1), -1, 1)
    assert nonnegative((4, 0, -4, 0, 1), -2, 2)
    assert nonnegative((0, 1, -1), 0, 1)
    assert nonnegative((0, 1), 0, 2)
    assert not nonnegative((2, 0, -1), -2, 2)
    assert not nonnegative((0, 0, 0, 1), -1, 1)
    assert not nonnegative((-1, 0, 2, 0, -1), -1, 1)
    assert nonnegative((0, -1), 0, 0) and not nonnegative((0, -1), 0, 1)
    checked = 8

    # Compare independent exact radicals at rational probe points. The
    # square root of the pressure sum is squared only with known sign.
    for a, b, e, k in product(range(8), range(6), range(5), (1, 2)):
        slack = a - b - k * k * e
        expected = slack >= 0 and slack**2 >= 4 * b * k * k * e
        assert prefix_encloses((0, 0, a), (0, 0, b), (0, 0, e), k, -1, 1) == expected
        checked += 1
    # The minimum of the fixed-weight quadratic certificate can be more
    # conservative than the triangle condition with varying directions.
    # (1+t)^2 + (1-t)^2 is not the relevant comparison: the sum of
    # magnitudes of 1+t and 1-t is exactly two throughout [-1,1].
    assert prefix_encloses((0, 0, 4), (1, 2, 1), (1, -2, 1), 1, -1, 1)
    assert not prefix_encloses((0, 0, 3), (1, 2, 1), (1, -2, 1), 1, -1, 1)
    # Exhaustive integer-factor controls hit even and odd multiplicities
    # at boundaries and inside the interval.
    for locations in product(range(-2, 3), repeat=4):
        poly = (1,)
        for root in locations:
            poly = multiply(poly, (-root, 1))
        points = [Fraction(x, 2) for x in range(-2, 3)]
        expected = all(at(poly, p) >= 0 for p in points)
        assert nonnegative(poly, -1, 1) == expected
        checked += 1
    return checked + 2


def fixed_guard_controls():
    count = 0
    for terms in product(range(-4, 5), repeat=3):
        expect = covered((tuple(-value for value in terms),), 0, 1)
        assert expect == nonnegative_unit_quadratic(terms)
        count += 1
    assert prefix_dyadic((0, 0, 16), (0, 0, 4), (0, 0, 1), 1, -1, 1)
    assert not prefix_dyadic((0, 0, 3), (0, 0, 4), (0, 0, 1), 1, -1, 1)
    return count + 2


def reduced_guard_controls():
    count = 0
    for a, b, c in product(range(-4, 5), repeat=3):
        terms = a * 2**38 + 3, b * 2**39 - 1, c * 2**40 + 5
        exact = nonnegative_unit_quadratic(terms)
        for bits in (3, 8, 30):
            admitted = guarded_unit_quadratic(terms, bits)
            assert not admitted or exact
            count += 1
    assert guarded_unit_quadratic((0, 0, 0), 30)
    assert not guarded_unit_quadratic((-2**40 + 1, 2**40 - 1, 0), 4)
    return count + 2
