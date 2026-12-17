"""One scalar residual projection sharpens a static receiver error bound."""

from fractions import Fraction
from itertools import product
from math import lcm

from learned_gemm_causal_scales import dot, gram, spectral_cap
from paired_prefix_bound import add, pair_energy, scaled, subtract
from projected_receiver_floor import loewner_upper, positive
from receiver_spectral_information import ceil_root, spectral_window
from shared_shift_precision_gate import round_div


def transpose_product(weight, out):
    return [dot(row, out) for row in zip(*weight, strict=True)]


def compile_direction(weight):
    vector = max(weight, key=lambda row: dot(row, row))
    for _ in range(10):
        projected = [dot(row, vector) for row in weight]
        image = transpose_product(weight, projected)
        shift = max(0, max(map(abs, image)).bit_length() - 48)
        vector = [value >> shift for value in image]
    size = max(map(abs, vector))
    if not size:
        return (1, *([0] * (len(vector) - 1)))
    return tuple(round_div(127 * value, size) for value in vector)


def preprocess(weight, vector):
    """Compile rational coefficients for z=v^T delta and ||delta||^2."""
    n = dot(vector, vector)
    assert n > 0
    projected = [dot(row, vector) for row in weight]
    strength = dot(projected, projected)
    reverse = transpose_product(weight, projected)
    coupling = [n * value - strength * coefficient for value, coefficient in zip(reverse, vector, strict=True)]
    assert dot(vector, coupling) == 0
    gamma = Fraction(dot(coupling, coupling), n**3)
    complement = [[n * value - scale * coefficient for value, coefficient in zip(row, vector, strict=True)]
                  for row, scale in zip(weight, projected, strict=True)]
    next_gram = gram(complement)
    ceiling = spectral_window(next_gram, spectral_cap(next_gram))["upper"]
    perpendicular = Fraction(ceiling, n**2)
    root = ceil_root(-(-gamma.numerator // gamma.denominator), 2)
    base = max(root, 1)
    profiles = []
    for alpha in (Fraction(base, 4), Fraction(base), Fraction(base * 4)):
        parallel = Fraction(strength, n) + alpha
        beta = perpendicular + gamma / alpha
        adjustment = (parallel - beta) / n
        den = lcm(beta.denominator, adjustment.denominator)
        profiles.append((int(beta * den), int(adjustment * den), den))
    return dict(direction=vector, n=n, constant=ceiling, gamma=str(gamma),
                perpendicular=str(perpendicular), profiles=profiles)


def upper(residual_gram, projections, profile):
    a, b, denominator = profile
    projected = (projections[1] ** 2, 2 * projections[0] * projections[1], projections[0] ** 2)
    return add(scaled(residual_gram, a), scaled(projected, b)), denominator


def comparison(denominator, error, divisor, sector):
    floor, scale = denominator
    estimate, estimate_scale = error
    slack = subtract(scaled(floor, estimate_scale), scaled(estimate, scale * divisor**2))
    return positive(slack, *sector, bits=30)


def row_inputs(weight, residuals, profiles):
    vector = profiles["direction"]
    projections = tuple(dot(values, vector) for values in residuals)
    moments = pair_energy(*residuals)
    exact = pair_energy(*([dot(row, delta) for row in weight] for delta in residuals))
    bounds = tuple(upper(moments, projections, coefficients) for coefficients in profiles["profiles"])
    assert all(loewner_upper(scaled(exact, den), gramian) for gramian, den in bounds)
    return dict(exact=exact, residual=moments, projections=projections, bounds=bounds)


def controls():
    checked = 0
    for weight in (
            ((8, 0), (0, 1)), ((0, 0), (0, 0)), ((3, 5), (1, -3)),
            ((3, 5, 1), (2, -3, 0), (3, 2, -2))):
        dimensions = len(weight[0])
        prof = preprocess(weight, compile_direction(weight))
        corners = list(product((-3, 0, 2), repeat=dimensions))
        for left, right in product(corners, repeat=2):
            data = row_inputs(weight, (left, right), prof)
            for estimate, agree in product(data["bounds"], ((0, 1), (-1, 0))):
                assert loewner_upper(scaled(data["exact"], estimate[1]), estimate[0])
                checked += 1
    # The global inverse bound is tight on a direction that is absent
    # from these residuals. The signed projection removes that direction.
    weight = ((8, 0), (0, 1))
    prof = preprocess(weight, (1, 0))
    data = row_inputs(weight, ((0, 4), (0, 2)), prof)
    assert data["projections"] == (0, 0)
    assert all(values == scaled(data["exact"], denominator) for values, denominator in data["bounds"])
    return checked
