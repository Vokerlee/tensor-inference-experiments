"""Exact reference for a paid partial-Gram loss-contrast observer.

Stdlib only. This specifies decoded-real arithmetic, not a native kernel,
hardware timing, network accuracy guarantee or new quadratic theorem.
"""

from fractions import Fraction as F


LEVELS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 384)
K, N = 384, 96


def binary(exponent):
    return F(2) ** exponent


def decoded(word):
    if type(word) is not int or not 0 <= word < 2**32:
        raise ValueError("a binary32 word is required")
    exponent, trailing = (word >> 23) & 255, word & 0x7FFFFF
    if exponent == 255:
        raise ValueError("nonfinite binary32 word")
    value = trailing * binary(-149) if not exponent else (2**23 + trailing) * binary(exponent - 150)
    return -value if word >> 31 else value


def nearest_integer(value):
    q, remainder = divmod(value.numerator, value.denominator)
    return q + (2 * remainder > value.denominator
                or 2 * remainder == value.denominator and q % 2 != 0)


def rounded_word(value, *, upward=False):
    value = F(value)
    if upward and value < 0:
        raise ValueError("upward conversion here requires a nonnegative value")
    sign = 0x80000000 if value < 0 else 0
    magnitude = abs(value)
    if not magnitude:
        return 0
    leading = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    leading -= magnitude < binary(leading)
    exponent = max(-126, leading)
    ratio = magnitude / binary(exponent - 23)
    significand = (-(-ratio.numerator // ratio.denominator) if upward
                   else nearest_integer(ratio))
    if significand == 2**24:
        significand //= 2
        exponent += 1
    if exponent > 127:
        raise ValueError("binary32 range exceeded")
    if significand < 2**23:
        return sign | significand
    return sign | ((exponent + 127) << 23) | (significand - 2**23)


def integer_units(values):
    values = tuple(values)
    exponent = min((1 - v.denominator.bit_length() for v in values), default=0)
    unit = binary(exponent)
    ratios = tuple(v / unit for v in values)
    if any(v.denominator != 1 for v in ratios):
        raise ValueError("dyadic values required")
    return tuple(v.numerator for v in ratios), exponent


def encodings(words, bits):
    if len(words) != K or bits not in (4, 6):
        raise ValueError("complete K384 source and a declared coarse query required")
    source = tuple(map(decoded, words))
    fine, coarse, scale_words, fine_codes, coarse_codes = [], [], [], [], []
    stride = 2 ** (8 - bits)
    for first in range(0, K, 256):
        group = source[first:first + 256]
        maximum = max(map(abs, group))
        sw = rounded_word(maximum / 127 if maximum else F(1), upward=True)
        if not 0x00800000 <= sw < 0x7F800000:
            raise ValueError("normal finite scale required")
        scale = decoded(sw)
        scale_words.append(sw)
        for value in group:
            quotient = decoded(rounded_word(value / scale))
            q = min(127, max(-127, nearest_integer(quotient)))
            r = min(2 ** (bits - 1) - 1,
                    max(-2 ** (bits - 1), nearest_integer(F(q, stride))))
            fine_codes.append(q)
            coarse_codes.append(r)
            fine.append(rounded_word(q * scale))
            coarse.append(rounded_word(r * stride * scale))
    return dict(fine=fine, coarse=coarse, scale_words=scale_words,
                fine_codes=fine_codes, coarse_codes=coarse_codes)


def prepare(weight_words):
    if len(weight_words) != N or any(len(row) != K for row in weight_words):
        raise ValueError("complete N96/K384 receiver required")
    values, weight_exponent = integer_units(decoded(w) for row in weight_words for w in row)
    columns = tuple(tuple(values[j * K + i] for j in range(N)) for i in range(K))
    gram = [[0] * K for _ in range(K)]
    for i, left in enumerate(columns):
        for j in range(i, K):
            entry = sum(a * b for a, b in zip(left, columns[j]))
            gram[i][j] = gram[j][i] = entry
    exponent = 2 * weight_exponent
    unit = binary(exponent)
    rows, radius_words, radii, mass = [], {v: [] for v in LEVELS}, {v: [] for v in LEVELS}, []
    for i, row in enumerate(gram):
        order = [i] + sorted((j for j in range(K) if j != i), key=lambda j: (-abs(row[j]), j))
        selected = []
        tail = sum(map(abs, row))
        mass.append(tail)
        for count in range(K + 1):
            if count in radii:
                rw = rounded_word(tail * unit, upward=True)
                exact = decoded(rw) / unit
                if exact.denominator != 1:
                    raise ValueError("unexpected descriptor grid")
                radius_words[count].append(rw)
                radii[count].append(exact.numerator)
            if count < K:
                j = order[count]
                word = rounded_word(row[j] * unit)
                coefficient = decoded(word) / unit
                if coefficient.denominator != 1:
                    raise ValueError("unexpected coefficient grid")
                coefficient = coefficient.numerator
                tail += abs(row[j] - coefficient) - abs(row[j])
                selected.append((j, word, coefficient))
        rows.append(tuple(selected))
    return dict(rows=tuple(rows), radii=radii, radius_words=radius_words,
                row_mass=tuple(mass), gamma=max(mass), exponent=exponent,
                weight_exponent=weight_exponent,
                preparation_products=N * K * (K + 1) // 2,
                distinct_output_rows=len(set(tuple(row) for row in weight_words)),
                distinct_input_columns=len(set(zip(*weight_words))))


def source_state(words, encoding):
    values = [decoded(w) for row in (words, encoding["fine"], encoding["coarse"]) for w in row]
    integers, exponent = integer_units(values)
    x, fine, coarse = (integers[i * K:(i + 1) * K] for i in range(3))
    a = tuple(y - z for y, z in zip(fine, x))
    c = tuple(y - z for y, z in zip(coarse, x))
    return dict(a=a, c=c, d=tuple(y - z for y, z in zip(c, a)),
                u=tuple(y + z for y, z in zip(c, a)), exponent=exponent)


def evaluate(state, rows, radii, count):
    """Only source state and the selected descriptor enter this interface."""
    active = tuple(i for i, value in enumerate(state["d"]) if value)
    total = sum(state["d"][i] * sum(coefficient * state["u"][j]
                for j, _, coefficient in rows[i][:count]) for i in active)
    radius = max(map(abs, state["u"])) * sum(abs(state["d"][i]) * radii[i] for i in active)
    s = len(active)
    return dict(z=total, radius=radius, raw_lower=total - radius,
                raw_upper=total + radius, changed=s,
                work=dict(selected_coefficient_products=s * count,
                          selected_accumulations=s * count,
                          outer_products=s, outer_accumulations=s,
                          tail_products=s + 1, tail_accumulations=s,
                          descriptor_payload_reads=6 * s * count + 4 * s,
                          source_word_gather_bytes=12 * s * count,
                          retained_source_words_bytes=12 * K,
                          source_residual_pass_values=K,
                          level_descriptor_payload=6 * K * count + 4 * K,
                          direct_products=N * (K + s), dense_residual_products=2 * N * K))


def controls(state, row_mass, gamma):
    c = state["c"]
    return dict(norm=gamma * sum(v * v for v in c),
                weighted=sum(m * v * v for m, v in zip(row_mass, c)))
