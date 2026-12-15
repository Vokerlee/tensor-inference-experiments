"""Exact dyadic Gram/congruence bounds; no eigensolver result is trusted."""

from fractions import Fraction


def fixed(matrix: list[list[float]]) -> tuple[list[list[int]], int]:
    ratios = [[value.as_integer_ratio() for value in row] for row in matrix]
    exponent = -max(denominator.bit_length() - 1
                    for row in ratios for _, denominator in row)
    integers = [[numerator << (-exponent - (denominator.bit_length() - 1))
                 for numerator, denominator in row] for row in ratios]
    return integers, exponent


def power_two(exponent: int) -> Fraction:
    return Fraction(1 << exponent) if exponent >= 0 else Fraction(1, 1 << -exponent)


def gram(rows: list[list[int]]) -> list[list[int]]:
    columns = list(zip(*rows, strict=True))
    size = len(columns)
    result = [[0] * size for _ in range(size)]
    for i, left in enumerate(columns):
        for j in range(i, size):
            value = sum(a * b for a, b in zip(left, columns[j], strict=True))
            result[i][j] = result[j][i] = value
    return result


def multiply(left: list[list[int]], right: list[list[int]]) -> list[list[int]]:
    columns = list(zip(*right, strict=True))
    return [[sum(a * b for a, b in zip(row, column, strict=True))
             for column in columns] for row in left]


def limits(matrix: list[list[int]]) -> tuple[int, int]:
    intervals = [(row[i] - (sum(map(abs, row)) - abs(row[i])),
                  row[i] + (sum(map(abs, row)) - abs(row[i])))
                 for i, row in enumerate(matrix)]
    return min(a for a, _ in intervals), max(b for _, b in intervals)


def encode(value: Fraction) -> list[str]:
    return [str(value.numerator), str(value.denominator)]


def frame_bounds(g: list[list[int]], exponent: int,
                 frame: list[list[float]]) -> dict:
    q, qe = fixed(frame)
    qt = list(map(list, zip(*q, strict=True)))
    s = multiply(qt, q)
    h = multiply(qt, multiply(g, q))
    sl, su = limits(s)
    hl, hu = limits(h)
    result = {"s_min": str(sl), "s_max": str(su), "h_min": str(hl),
              "h_max": str(hu), "frame_exponent": qe,
              "frame_accepted": sl > 0}
    if sl <= 0:
        return result
    scale = power_two(2 * exponent)
    lower = max(Fraction(0), Fraction(hl, su)) * scale
    upper = Fraction(hu, sl) * scale
    rayleigh = [Fraction(h[i][i], s[i][i]) * scale for i in range(len(s))]
    result.update({"lambda_lower": encode(lower), "lambda_upper": encode(upper),
                   "lambda_min_upper": encode(min(rayleigh)),
                   "lambda_max_lower": encode(max(rayleigh)),
                   "condition_upper": encode(upper / lower) if lower else None})
    return result


def rayleigh(g: list[list[int]], exponent: int, vector: list[float]) -> Fraction:
    q, _ = fixed([vector])
    v = q[0]
    denominator = sum(x * x for x in v)
    if not denominator:
        raise ValueError("nonzero Rayleigh vector required")
    numerator = sum(v[i] * sum(a * b for a, b in zip(row, v, strict=True))
                    for i, row in enumerate(g))
    return Fraction(numerator, denominator) * power_two(2 * exponent)
