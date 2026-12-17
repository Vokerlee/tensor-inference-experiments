"""Bracket the best spectral bound attainable with a source Gram alone."""

from fractions import Fraction


def square(matrix):
    columns = tuple(zip(*matrix, strict=True))
    return [[sum(a * b for a, b in zip(row, col, strict=True)) for col in columns] for row in matrix]


def infinity_norm(matrix):
    return max(sum(map(abs, row)) for row in matrix)


def ceil_root(value, degree):
    assert value >= 0 and degree > 0
    low, high = 0, 1 << ((value.bit_length() + degree - 1) // degree)
    while low < high:
        middle = (low + high) // 2
        if middle**degree >= value:
            high = middle
        else:
            low = middle + 1
    return high


def spectral_window(gram, baseline, power=4):
    """Integer upper bound from ||G^p||_infinity and rational Rayleigh floor.

    G is a positive-semidefinite output Gram WW^T. Offline matrix algebra
    does not execute in the packing observer.
    """
    assert power in (2, 4, 8)
    current = gram
    exponent = 1
    while exponent < power:
        current = square(current)
        exponent *= 2
    ceiling = min(baseline, ceil_root(infinity_norm(current), exponent))

    best = Fraction(max(gram[i][i] for i in range(len(gram))))
    vector = max(gram, key=lambda row: sum(x * x for x in row))
    for _ in range(12):
        numerator = [sum(a * b for a, b in zip(row, vector, strict=True)) for row in gram]
        norm = sum(x * x for x in vector)
        if not norm:
            break
        rayleigh = Fraction(sum(x * y for x, y in zip(numerator, vector, strict=True)), norm)
        best = max(best, rayleigh)
        shift = max(0, max(map(abs, numerator)).bit_length() - 56)
        vector = [value >> shift for value in numerator]
    assert 0 <= best <= ceiling <= baseline
    return dict(baseline=baseline, upper=ceiling, lower=best, power=power)


def dyadic_metric(weights, group, spectral_cap, gram):
    """Compile a diagonal source metric using only decoded weight column norms."""
    from itertools import chain

    columns = tuple(zip(*weights, strict=True))
    assert len(columns) % group == 0
    energies = [sum(x * x for x in col) for col in columns]
    peaks = [max(energies[i:i + group]) for i in range(0, len(columns), group)]
    powers = [(energy.bit_length() - 1) // 2 if energy else 0 for energy in peaks]
    base = min(powers)
    shifts = tuple(chain.from_iterable((value - base,) * group for value in powers))
    largest = max(shifts)
    normalized = [[x << (largest - shift) for x, shift in zip(row, shifts, strict=True)] for row in weights]
    covariance = gram(tuple(zip(*normalized, strict=True)))
    ceiling = spectral_window(covariance, spectral_cap(covariance))["upper"]
    return dict(group=group, shifts=shifts, exponent=2 * largest, cap=ceiling)


def controls():
    window = spectral_window([[4, 0], [0, 1]], 4)
    assert window["lower"] == window["upper"] == 4
    window = spectral_window([[2, 1], [1, 2]], 3)
    assert window["lower"] <= 3 == window["upper"]
    window = spectral_window([[0, 0], [0, 0]], 0)
    assert window["lower"] == window["upper"] == 0
    # For equal Gram [[1,0],[0,1]], residual coordinate swaps keep
    # the observation fixed and send the t=0 error to either eigenaxis.
    weight = (2, 1)
    first, second = (1, 0), (0, 1)
    assert sum((a * b)**2 for a, b in zip(weight, first, strict=True)) == 4
    assert sum((a * b)**2 for a, b in zip(weight, second, strict=True)) == 1
    return 4
