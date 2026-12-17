"""Check which paired error contracts survive an exact change of convolution lowering."""

from fractions import Fraction
from itertools import product
from random import Random

from paired_prefix_bound import pair_energy, scaled, subtract
from parametric_receiver_admission import budget_coefficients, covered


# F(2,3) uses integer input/output factors and a kernel factor scaled by two.
INPUT = ((1, 0, -1, 0), (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, 0, -1))
KERNEL_X2 = ((2, 0, 0), (1, 1, 1), (1, -1, 1), (0, 0, 2))
OUTPUT = ((1, 1, 1, 0), (0, 1, -1, -1))


def flatten(rows):
    return tuple(value for row in rows for value in row)


def two_axes(transform, tile):
    first = tuple(tuple(sum(coeff * tile[i][j] for i, coeff in enumerate(factors))
                        for j in range(len(tile[0]))) for factors in transform)
    return tuple(tuple(sum(coeff * value for coeff, value in zip(factors, row, strict=True))
                       for factors in transform) for row in first)


def im2col(patch, kernel):
    return tuple(4 * sum(patch[y + j][x + i] * kernel[j][i] for j, i in product(range(3), repeat=2))
                 for y, x in product(range(2), repeat=2))


def round_grid(values, step):
    return tuple(tuple(step * round(Fraction(value, step)) for value in row) for row in values)


def transformed(patch, kernel, step=1):
    image = round_grid(two_axes(INPUT, patch), step)
    weights = two_axes(KERNEL_X2, kernel)
    products = tuple(tuple(a * b for a, b in zip(left, right, strict=True))
                     for left, right in zip(image, weights, strict=True))
    return flatten(two_axes(OUTPUT, products))


def pair_control(patches, kernel, step):
    reference, early, late, residuals = [], [], [], []
    for patch in patches:
        exact = im2col(patch, kernel)
        assert exact == transformed(patch, kernel)
        quantized = round_grid(patch, step)
        packed = im2col(quantized, kernel)
        assert packed == transformed(quantized, kernel)
        reference.append(exact)
        early.append(subtract(packed, exact))
        late.append(subtract(transformed(patch, kernel, step), exact))
        residuals.append(subtract(flatten(quantized), flatten(patch)))
    reference_gram = pair_energy(*reference)
    early_gram = pair_energy(*early)
    late_gram = pair_energy(*late)

    # Direct and transform-based exact maps coincide. The squared
    # Frobenius norm of the common map is four equal row norms, with
    # an additional factor 4^2 from the scaled results.
    cap = 64 * sum(value * value for value in flatten(kernel))
    upper = scaled(pair_energy(*residuals), cap)
    a, b, c = subtract(upper, early_gram)
    assert a >= 0 and c >= 0 and b * b <= 4 * a * c
    methods = []
    for k in (1, 2, 4):
        old = covered((budget_coefficients(reference_gram, upper, k),), -1, 1)
        actual_early = covered((budget_coefficients(reference_gram, early_gram, k),), -1, 1)
        actual_late = covered((budget_coefficients(reference_gram, late_gram, k),), -1, 1)
        assert not old or actual_early
        methods.append(dict(denominator=k, raw_certificate=old, early=actual_early, transformed_cast=actual_late))
    return dict(reference=reference_gram, early=early_gram, transformed_cast=late_gram,
                residual_bound=upper, decisions=methods)


def study():
    unity = tuple((1,) * 4 for _ in range(4))
    weights = tuple((1,) * 3 for _ in range(3))
    assert im2col(unity, weights) == (36,) * 4
    assert im2col(round_grid(unity, 2), weights) == (0,) * 4
    assert transformed(unity, weights, 2) == (36,) * 4

    rng = Random(1733)
    records = []
    for _ in range(96):
        patches = tuple(tuple(tuple(rng.randint(-9, 9) for _ in range(4)) for _ in range(4)) for _ in range(2))
        kernel = tuple(tuple(rng.randint(-4, 4) for _ in range(3)) for _ in range(3))
        records.append(dict(step=4, patches=patches, kernel=kernel, **pair_control(patches, kernel, 4)))
    assert any(row["early"] != row["transformed_cast"] for row in records)
    return dict(controls=3, rows=records)
