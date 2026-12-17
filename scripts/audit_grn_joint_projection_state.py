"""Audit the exact and finite state of a delayed GRN-to-FC2 projection."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from math import fsum, isqrt, sqrt
from pathlib import Path

from archived_grn_fc2_credit import GRID, K, N, SPATIAL, units
from grn_signed_statistic_update import EPS, POSITIONS, source_data
from partial_gram_contrast import decoded, rounded_word


PRIMES = (65521, 1000003)
PREFIXES = (tuple(range(128)), tuple(range(256)), tuple(range(128, K)), tuple(range(K)))


def field_rank(rows, prime):
    basis = {}
    for row in rows:
        reduced = [value % prime for value in row]
        for column, value in enumerate(reduced):
            if not value:
                continue
            previous = basis.get(column)
            if previous is None:
                inverse = pow(value, -1, prime)
                basis[column] = [v * inverse % prime for v in reduced[column:]]
                break
            reduced[column:] = [(a - value * b) % prime
                                for a, b in zip(reduced[column:], previous, strict=True)]
    return len(basis)


def rank(rows):
    upper = min(len(rows), len(rows[0]))
    first = field_rank(rows, PRIMES[0])
    if first == upper:
        return dict(lower=first, upper=upper, prime=PRIMES[0])
    second = field_rank(rows, PRIMES[1])
    return dict(lower=max(first, second), upper=upper, prime=PRIMES[1] if second > first else PRIMES[0])


def restrict(matrix, columns):
    return [tuple(vector[i] for i in columns) for vector in matrix]


def rank_certificate(weights, coefficients, chosen):
    basic = restrict(weights, chosen)
    weighted = [tuple(value * coefficients[i] for i, value in zip(chosen, row, strict=True)) for row in basic]
    return rank(basic), rank(basic + weighted)


def ranks(weights, coefficients):
    sections = []
    for chosen in PREFIXES:
        base, joined = rank_certificate(weights, coefficients, chosen)
        sections.append(dict(first=chosen[0], columns=len(chosen), fc2=base, joined=joined))
    weighted = [[value * coefficients[i] for i, value in enumerate(row)] for row in weights]
    separate = list(weights)
    for first in range(0, K, 128):
        separate.extend(tuple(value if first <= i < first + 128 else 0 for i, value in enumerate(row))
                        for row in weighted)
    independent = rank(separate)
    anchors = []
    # Each control retains an initial part of a 256-column prefix as raw
    # coordinates. Other subsets can behave differently.
    for count in (32, 64, 96, 128, 160, 192):
        base, joined = rank_certificate(weights, coefficients, tuple(range(count, 256)))
        anchors.append(dict(saved=count, unresolved_columns=256-count, fc2=base, joined=joined,
                            sufficient=base["lower"] == joined["upper"],
                            impossible=joined["lower"] > base["upper"]))
    return dict(prefixes=sections, independent_denominators=independent, anchor_controls=anchors)


def represented_norms(values, source_unit):
    energy = [0] * K
    for p in range(SPATIAL):
        for i, value in enumerate(values[p * K:(p + 1) * K]):
            energy[i] += value * value
    norms = []
    for e in energy:
        candidate = rounded_word(Fraction.from_float(sqrt(e)) * source_unit)
        norm = decoded(candidate)
        x = e * source_unit**2
        if candidate:
            low = ((decoded(candidate - 1) + norm) / 2)**2
            high = ((decoded(candidate + 1) + norm) / 2)**2
            assert low <= x <= high and (low < x < high or candidate % 2 == 0)
        else:
            assert x <= (decoded(1) / 2)**2
        norms.append(norm)
    return norms, energy


def fixed_coefficients(values, source_unit, gamma):
    norms, energy = represented_norms(values, source_unit)
    coefficients = [units(rounded_word(gain * norm)) for gain, norm in zip(gamma, norms, strict=True)]
    common = 1 / (sum(norms) / K + EPS)
    upper = [isqrt(e) for e in energy]
    return coefficients, common, energy, [n + int(n*n < e) for n, e in zip(upper, energy, strict=True)]


def narrow_integer(values, bits=8):
    peak = max(map(abs, values))
    limit = (1 << (bits - 1)) - 1
    needed = (peak + limit - 1) // limit
    step = (1 << (needed - 1).bit_length()) if needed else 1
    result = []
    for value in values:
        quotient, rest = divmod(value, step)
        code = quotient + (2 * rest > step or (2 * rest == step and quotient % 2 != 0))
        assert -limit <= code <= limit
        result.append(code * step)
    return result


def round_binary(value, unit, bits):
    exponent = unit.numerator.bit_length() - unit.denominator.bit_length()
    assert unit == Fraction(2)**exponent
    distance = max(0, abs(value).bit_length() - bits, (-133 if bits == 8 else -149) - exponent)
    scale = 1 << distance
    quotient, remainder = divmod(value, scale)
    return (quotient + (2 * remainder > scale or (2 * remainder == scale and quotient % 2 != 0))) * scale


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def partials(weights, coefficient, row, chosen):
    source = [row[i] for i in chosen]
    weighted = [row[i] * coefficient[i] for i in chosen]
    matrix = restrict(weights, chosen)
    return [dot(source, column) for column in matrix], [dot(weighted, column) for column in matrix]


def errors(views, reference, unit):
    expected = [float(value * unit) for value in reference]
    answer = {}
    for name, result in views.items():
        values = [float(value * unit) for value in result]
        answer[name] = dict(reference=fsum(value**2 for value in expected),
                            error=fsum((a - b)**2 for a, b in zip(expected, values, strict=True)))
    return answer


def weighted_median(values, masses):
    pending = sum(masses)
    if not pending:
        return 0
    for value, mass in sorted(zip(values, masses, strict=True)):
        pending -= 2 * mass
        if pending <= 0:
            return value
    raise AssertionError("weighted median must exist")


def diagonal_approximations(weights, coefficient, energy, upper, chosen):
    gains = [coefficient[i] for i in chosen]
    by_output = {}
    for weight in restrict(weights, chosen):
        expected = [w*w*energy[i] for w,i in zip(weight, chosen, strict=True)]
        maximal = [abs(w)*upper[i] for w,i in zip(weight, chosen, strict=True)]
        average = Fraction(dot(expected, gains), sum(expected)) if sum(expected) else Fraction(0)
        center = weighted_median(gains, maximal)
        for label, estimate in (("one-mean", average), ("one-median", center)):
            radii = [mass * abs(gain-estimate) for mass,gain in zip(maximal, gains, strict=True)]
            by_output.setdefault(label, []).append((estimate, sum(radii)))
    assert all(median[1] <= mean[1] for median, mean in zip(by_output["one-median"], by_output["one-mean"], strict=True))
    return by_output


def numerical(weights, coefficient, values, unit, denominator, offsets, chosen, energy, upper):
    first_unit, second_unit = unit / GRID, unit / GRID**2
    multiplier = denominator / GRID
    complement = sorted(set(range(K)) - set(chosen))
    result = {key: Counter() for key in ("fp32-pair", "bf16-pair", "int8-pair", "int8-source",
                                         "one-mean", "one-mean-bf16", "one-median")}
    diagonal = diagonal_approximations(weights, coefficient, energy, upper, chosen)
    for position in POSITIONS:
        row = values[position * K:(position + 1) * K]
        base, add = partials(weights, coefficient, row, chosen)
        full_base, full_add = partials(weights, coefficient, row, range(K))
        tail_base, tail_add = partials(weights, coefficient, row, complement)
        assert all(a+b==c for a,b,c in zip(base,tail_base,full_base,strict=True))
        assert all(a+b==c for a,b,c in zip(add,tail_add,full_add,strict=True))
        offset = [Fraction(value, GRID**2) / first_unit for value in offsets]
        expected = [t + a + s + (d + b) * multiplier
                    for t, a, s, d, b in zip(tail_base, base, offset, tail_add, add, strict=True)]
        views = {}
        for label, description in diagonal.items():
            estimated = [a*g for a, (g, _) in zip(base, description, strict=True)]
            assert all(abs(b-bhat) <= bound for b,bhat,(_,bound) in zip(add,estimated,description,strict=True))
            views[label] = [t+a+s+(d+b)*multiplier
                            for t,a,s,d,b in zip(tail_base,base,offset,tail_add,estimated,strict=True)]
        chosen_codes = [round_binary(value, first_unit, 8) for value in base]
        views["one-mean-bf16"] = [t+a+s+(d+a*g)*multiplier
                                 for t,a,s,d,(g,_) in zip(tail_base,chosen_codes,offset,tail_add,diagonal["one-mean"],strict=True)]
        for bits, mode in ((24, "fp32-pair"), (8, "bf16-pair"), (0, "int8-pair")):
            a = [round_binary(value, first_unit, bits) for value in base] if bits else narrow_integer(base)
            b = [round_binary(value, second_unit, bits) for value in add] if bits else narrow_integer(add)
            views[mode] = [t+s+aa+(d+bb)*multiplier
                           for t,s,aa,d,bb in zip(tail_base,offset,a,tail_add,b,strict=True)]
        code = list(row)
        narrow = narrow_integer([row[i] for i in chosen])
        for i, value in zip(chosen, narrow, strict=True):
            code[i] = value
        a, b = partials(weights, coefficient, code, chosen)
        views["int8-source"] = [t+s+aa+(d+bb)*multiplier
                                for t,s,aa,d,bb in zip(tail_base,offset,a,tail_add,b,strict=True)]
        for mode, totals in errors(views, expected, first_unit).items():
            for key, value in totals.items():
                result[mode][key] += value
    bound_squares = {label: float(sum(radius**2 for _, radius in description) * (second_unit*denominator)**2)
                     for label, description in diagonal.items()}
    return {key: dict(value) for key, value in result.items()}, bound_squares


def literal_controls():
    tested = 0
    weight = ((1, 0), (0, 1))
    assert rank(weight)["lower"] == 2
    assert rank(((1, 2), (2, 4)))["lower"] == 1
    for x, y, h in product(range(-3, 4), range(-3, 4), (Fraction(1, 2), Fraction(2))):
        direct = (1 + 3 * h) * x + (1 - 2 * h) * y
        assert direct == x + y + h * (3 * x - 2 * y)
        tested += 1
    return tested + 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checked = literal_controls()
    data = []
    for block in range(3):
        values, unit, weights, offset, gamma, _, hashes = source_data(block)
        coefficients, denominator, energy, norms = fixed_coefficients(values, unit, gamma)
        scores, bounds = {}, {}
        for chosen in (PREFIXES[0], PREFIXES[1], PREFIXES[3]):
            size = str(len(chosen))
            scores[size], bounds[size] = numerical(weights, coefficients, values, unit, denominator, offset,
                                                    chosen, energy, norms)
        data.append(dict(block=block, ranks=ranks(weights, coefficients), errors=scores,
                         full_map_absolute_error_bound_squares=bounds, hashes=hashes))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(controls=checked, blocks=data), indent=2) + "\n")
    print(f"Verified {checked} controls and three archived GRN-to-FC2 linear-state profiles.")


if __name__ == "__main__":
    main()
