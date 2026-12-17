"""Lossless spatial coefficient representation for direct and F(2,3) routes."""

from itertools import product
from random import Random

from contrast_operand_lowering import KERNEL_X2, cover, rnd_div, transform


BASIS = ((1, 0, 1), (0, 1, 0), (1, 0, -1))
INVERSE_X2 = ((1, 0, 1), (0, 2, 0), (1, 0, -1))
WINOGRAD = ((1, 0, 1), (1, 1, 0), (1, -1, 0), (1, 0, -1))


def square(matrix, values):
    width = len(matrix[0])
    rows = tuple(tuple(values[i:i + width]) for i in range(0, len(values), width))
    assert len(rows) == width
    first = transform(matrix, rows)
    return tuple(value for column in zip(*transform(matrix, tuple(zip(*first, strict=True))), strict=True)
                 for value in column)


def direct(basis):
    numerator = square(INVERSE_X2, basis)
    assert all(value % 4 == 0 for value in numerator)
    return tuple(value // 4 for value in numerator)


def spatial(coordinates):
    return square(WINOGRAD, coordinates)


def weight_codes(values, bits=8):
    step = cover(values, bits)
    codes = tuple(rnd_div(value, 1 << step) for value in values)
    return codes, step


def signed_width(values):
    lo, hi = min(values), max(values)
    return 1 + max(max(0, hi).bit_length(), max(0, -lo - 1).bit_length())


def odd_factor(values):
    bit_or = 0
    for value in values:
        bit_or |= abs(value)
    return (bit_or & -bit_or).bit_length() - 1 if bit_or else 0


def packed(values, exponent):
    shift = odd_factor(values)
    codes = tuple(value >> shift for value in values)
    assert all(v == c << shift for v, c in zip(values, codes, strict=True))
    return codes, exponent + shift


def controls():
    checked = 0
    cases = [tuple(int(i == j) for j in range(9)) for i in range(9)]
    cases.extend(product((-128, 127), repeat=9))
    random = Random(20261217)
    cases.extend(tuple(random.randint(-128, 127) << random.randrange(8) for _ in range(9)) for _ in range(256))
    for raw in cases:
        basis = square(BASIS, raw)
        assert direct(basis) == raw
        exact = square(KERNEL_X2, raw)
        assert spatial(basis) == exact
        assert weight_codes(spatial(basis)) == weight_codes(exact)
        if all(-128 <= x <= 127 for x in raw):
            bound = (10, 9, 10, 9, 8, 9, 10, 9, 10)
            assert all(signed_width((value,)) <= bits for value, bits in zip(basis, bound, strict=True))
        checked += 1
    assert signed_width((-128, 127)) == 8 and signed_width((-129, 128)) == 9
    return checked
