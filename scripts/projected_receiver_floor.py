"""Squared receiver floors conditioned on already observed orthogonal lanes."""

from fractions import Fraction
from itertools import product
from random import Random

from paired_prefix_bound import add, guarded_unit_quadratic, pair_energy, scaled, subtract
from parametric_receiver_admission import covered


ZERO = (0, 0, 0)
LEVELS = ((1, 1), (7, 8), (4, 5), (3, 4), (2, 3), (1, 2), (1, 4))


def affine_floor(anchor, tail, eta, *, probe_anchor=ZERO, probe_tail=ZERO, probe_reference=ZERO):
    """Integer numerator and denominator for a projected affine energy floor."""
    p, q = eta
    assert 0 < p <= q
    a = scaled(subtract(anchor, probe_anchor), p * (q - p))
    t = scaled(subtract(tail, probe_tail), q * (p - q))
    return add(scaled(probe_reference, p * q), add(a, t)), p * q


def positive(coefficients, low, high, *, bits=None):
    if bits is None:
        return covered((scaled(coefficients, -1),), low, high)
    if low == high:
        a, b, c = coefficients
        return guarded_unit_quadratic((0, 0, (a * low + b) * low + c), bits)
    assert (low, high) in ((-1, 1), (-1, 0), (0, 1))
    a, b, c = coefficients
    return ((not high or guarded_unit_quadratic((a, b, c), bits))
            and (not low or guarded_unit_quadratic((a, -b, c), bits)))


def supports(floor, error, divisor, sector, *, bits=None):
    coefficients, scale = floor
    return positive(subtract(coefficients, scaled(error, scale * divisor**2)), *sector, bits=bits)


def loewner_upper(actual, bound):
    first, cross, second = subtract(bound, actual)
    return first >= 0 and second >= 0 and cross**2 <= 4 * first * second


def conditioned(anchor, tail, probe, eta):
    return affine_floor(anchor, tail, eta, probe_anchor=probe["anchor"],
                        probe_tail=probe["tail"], probe_reference=probe["reference"])


def check_controls():
    rng = Random(20261217)
    certificates = monotone = 0

    def energy(values):
        return pair_energy(*values)

    def cut(values, n):
        return tuple(v[:n] for v in values)

    for _ in range(140):
        anchor = tuple(tuple(rng.randint(-8, 8) for _ in range(8)) for _ in range(2))
        tail = tuple(tuple(rng.randint(-5, 5) for _ in range(8)) for _ in range(2))
        reference = tuple(add(a, t) for a, t in zip(anchor, tail, strict=True))
        upper = add(energy(tail), (rng.randrange(8), 0, rng.randrange(8)))
        for p, q in LEVELS:
            base = affine_floor(energy(anchor), upper, (p, q))[0]
            prev = base
            for n in (1, 2, 4, 8):
                selected_a, selected_t = cut(anchor, n), cut(tail, n)
                numerator, scale = affine_floor(
                    energy(anchor), upper, (p, q), probe_anchor=energy(selected_a),
                    probe_tail=energy(selected_t), probe_reference=energy(cut(reference, n)))
                increment = energy(tuple(add(scaled(a, p), scaled(t, q))
                                         for a, t in zip(selected_a, selected_t, strict=True)))
                assert subtract(numerator, base) == increment
                assert loewner_upper(prev, numerator)
                assert loewner_upper(numerator, scaled(energy(reference), scale))
                prev = numerator
                monotone += 1
        for eta, sector, divisor in product(LEVELS, ((-1, 0), (0, 1), (-1, -1)), (2, 4, 8)):
            residual = tuple(tuple(rng.randint(-2, 2) for _ in range(8)) for _ in range(2))
            floor = conditioned(energy(anchor), upper, dict(anchor=energy(cut(anchor, 4)),
                                tail=energy(cut(tail, 4)), reference=energy(cut(reference, 4))), eta)
            error = energy(residual)
            rounded = supports(floor, error, divisor, sector, bits=30)
            exact = supports(floor, error, divisor, sector)
            assert not rounded or exact
            assert not exact or supports((energy(reference), 1), error, divisor, sector)
            certificates += 1

    # Difference of nearly opposite anchors makes reverse triangle
    # vacuous. The two retained orthogonal coordinates still certify
    # the complete receiving reference in this finite control.
    anchor = pair_energy((3, 0), (2, 0))
    probe = dict(anchor=anchor, tail=pair_energy((0, 2), (0, -2)),
                 reference=pair_energy((3, 2), (2, -2)))
    error = pair_energy((1, 0), (0, 0))
    base = affine_floor(anchor, probe["tail"], (4, 5))
    result = conditioned(anchor, probe["tail"], probe, (4, 5))
    sector = (-1, 0)
    assert not supports(base, error, 2, sector)
    assert supports(result, error, 2, sector)
    return dict(certificates=certificates, monotone=monotone, witness=dict(anchor=anchor,
                tail=probe["tail"], error=error, sector=sector, projection=result))


def ratio(numerator, denominator):
    return str(Fraction(numerator, denominator))
