"""Complete finite-action minima and an exact unbounded rank-one lattice oracle."""

from itertools import product
from math import prod

from coarse_choice_laws import Case


def sources(case: Case):
    alphabet = range(3 if case.context == "BOUND" else 4)
    for source in product(alphabet, repeat=len(case.row)):
        if case.context == "BOUND" or 3 in source:
            yield source


def fine_error(row: tuple[int, ...], source: tuple[int, ...]) -> int:
    return sum(weight * (0, 1, -1, 0)[value]
               for weight, value in zip(row, source, strict=True))


def options(value: int, mode: str) -> tuple[int, ...]:
    if mode == "FIXED":
        return (0 if value < 2 else 3,)
    if mode == "ADJACENT":
        return (value,) if value in (0, 3) else (0, 3)
    if mode == "FULL":
        return (0, 3)
    raise ValueError("a finite action domain is required")


def bezout(row: tuple[int, ...]) -> tuple[int, tuple[int, ...]]:
    divisor = 0
    coefficients = [0] * len(row)
    for index, value in enumerate(row):
        previous, current = divisor, abs(value)
        left, next_left, right, next_right = 1, 0, 0, 1
        while current:
            quotient, remainder = divmod(previous, current)
            previous, current = current, remainder
            left, next_left = next_left, left - quotient * next_left
            right, next_right = next_right, right - quotient * next_right
        coefficients = [left * coefficient for coefficient in coefficients]
        coefficients[index] = right * (1 if value >= 0 else -1)
        divisor = previous
    if sum(a * b for a, b in zip(row, coefficients, strict=True)) != divisor:
        raise ArithmeticError("invalid image-lattice Bezout construction")
    return divisor, tuple(coefficients)


def minimum(case: Case, source: tuple[int, ...], lattice=None) -> tuple:
    fine = fine_error(case.row, source)
    if case.mode == "UNBOUNDED":
        divisor, coefficients = bezout(case.row) if lattice is None else lattice
        if divisor == 0:
            return fine, 0, (0,) * len(source), None
        target = sum(weight * value for weight, value in
                     zip(case.row, source, strict=True))
        lower = target // (3 * divisor)
        quotient = min((lower, lower + 1),
                       key=lambda q: ((6 * divisor * q - 2 * target) ** 2,
                                      abs(q), q))
        coarse = tuple(3 * quotient * coefficient for coefficient in coefficients)
        return fine, 6 * divisor * quotient - 2 * target, coarse, None
    books = [options(value, case.mode) for value in source]
    best = None
    for coarse in product(*books):
        error = 2 * sum(weight * (code - value) for weight, code, value in
                        zip(case.row, coarse, source, strict=True))
        key = (error * error, coarse)
        if best is None or key < best[0]:
            best = (key, error, coarse)
    if best is None:
        raise ArithmeticError("empty finite action set")
    return fine, best[1], best[2], prod(len(book) for book in books)
