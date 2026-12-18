"""Exact conditioning of the existing learned RMS pilot observer."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
import importlib.util
import json
from math import isqrt, lcm
from pathlib import Path
from zipfile import ZipFile

PARENT = Path(__file__).resolve().parents[1] / "2026-12-18-weight-aligned-pilot-cut"
COUNTS = (4, 16)


def parent():
    spec = importlib.util.spec_from_file_location("rms_pilot", PARENT / "replay.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = PARENT / "evidence.zip"
    assert sha256(path.read_bytes()).hexdigest() == "362527ff41adaae02c466c1c37c44887cbbae79cc44e9a19d5e5923710046819"
    with ZipFile(path) as evidence:
        return module, json.loads(gzip.decompress(evidence.read("report.json.gz")))


def inverse(matrix):
    n = len(matrix)
    table = [[Fraction(x) for x in row] + [Fraction(j == i) for j in range(n)]
             for i, row in enumerate(matrix)]
    for i, row in enumerate(table):
        pivot = row[i]
        assert pivot > 0  # Leading principal minors of the exact pilot Gram are positive.
        row[:] = [x / pivot for x in row]
        for j, other in enumerate(table):
            if i != j:
                multiplier = other[i]
                other[:] = [x - multiplier * y for x, y in zip(other, row, strict=True)]
    return [row[n:] for row in table]


def mul(left, right, dot):
    columns = tuple(zip(*right, strict=True))
    return [[dot(row, column) for column in columns] for row in left]


def prepare(model, kernel, order, count):
    selected, tail = order[:count], order[count:]
    pilot_gram = [[kernel[i][j] for j in selected] for i in selected]
    rational = inverse(pilot_gram)
    denominator = lcm(*(value.denominator for row in rational for value in row))
    scaled_inverse = [[int(value * denominator) for value in row] for row in rational]
    for i, row in enumerate(mul(pilot_gram, scaled_inverse, model.dot)):
        assert row == [denominator if i == j else 0 for j in range(count)]
    cross = [[kernel[i][j] for j in selected] for i in tail]
    map_to_tail = mul(cross, scaled_inverse, model.dot)
    center_gram = model.gram(tuple(zip(*map_to_tail, strict=True)))
    shifted = [[denominator * kernel[i][j] - model.dot(x, y)
                for j, y in zip(tail, cross, strict=True)]
               for i, x in zip(tail, map_to_tail, strict=True)]
    tail_cap = model.spectral(shifted, range(len(tail)))[2]
    pivot = max(range(len(tail)), key=lambda index: shifted[index][index])
    coefficients = [model.dot(row, shifted[pivot]) for row in shifted]
    direction = [Fraction(model.dot(row, coefficients), denominator) for row in shifted]
    direction_energy = model.dot(coefficients, direction)
    assert direction_energy > 0
    return dict(denominator=denominator, inverse=scaled_inverse, center=center_gram,
                tail_cap=tail_cap, tail=tail, lift=map_to_tail, direction=direction,
                direction_energy=direction_energy)


def form(matrix, vector, dot):
    return sum(a * dot(row, vector) for a, row in zip(vector, matrix, strict=True))


def ceil(value):
    return -(-value.numerator // value.denominator)


def upper(model, p, source_energy, prepared):
    denominator = prepared["denominator"]
    removed = Fraction(form(prepared["inverse"], p, model.dot), denominator)
    assert 0 <= removed <= source_energy
    remaining = Fraction(prepared["tail_cap"], denominator) * (source_energy - removed)
    center = Fraction(form(prepared["center"], p, model.dot), denominator**2)
    assert remaining >= 0 and center >= 0
    cross = model.ceil_root(ceil(remaining * center))
    return model.dot(p, p) + ceil(remaining + center) + 2 * cross, source_energy - removed


def root_interval(square):
    assert isinstance(square, Fraction) and square >= 0
    scale = 1 << 192
    root = isqrt(square.numerator * scale**2 // square.denominator)
    low = Fraction(root, scale)
    return low, low if low**2 == square else Fraction(root + 1, scale)


def witnesses(model, reference, epsilon, order, p, remaining_energy, prepared):
    """Enclose RMS violations for equal-pilot residuals on the same error sphere."""
    count = len(p)
    denominator = prepared["denominator"]
    center = [Fraction(0)] * len(reference)
    for index, value in zip(order[:count], p, strict=True):
        center[index] = Fraction(value)
    for index, row in zip(prepared["tail"], prepared["lift"], strict=True):
        center[index] = Fraction(model.dot(row, p), denominator)
    base = [y + offset for y, offset in zip(reference, center, strict=True)]
    direction = prepared["direction"]
    reference_tail = [reference[i] for i in prepared["tail"]]
    base_tail = [base[i] for i in prepared["tail"]]
    square = remaining_energy / prepared["direction_energy"]
    left, right = root_interval(square)
    cross = 2 * model.dot(base_tail, direction)
    dot_shift = model.dot(reference_tail, direction)
    base_dot = model.dot(reference, base)
    base_energy = model.dot(base, base) + square * model.dot(direction, direction)
    original_energy = model.dot(reference, reference)
    r = original_energy + epsilon
    failures = dict.fromkeys(model.TOLERANCES, False)
    for sign in (-1, 1):
        a, b = sorted((sign * left * cross, sign * right * cross))
        c, d = sorted((sign * left * dot_shift, sign * right * dot_shift))
        candidate_low = max(0, base_energy + a)
        candidate_high = base_energy + b
        dot_high = base_dot + d
        dot_abs = max(abs(base_dot + c), abs(dot_high))
        for divisor in model.TOLERANCES:
            lhs = (divisor**2 - 1) * original_energy * (candidate_low + epsilon) + divisor**2 * candidate_low * r
            rhs_square = (2 * divisor**2 * dot_abs)**2 * r * (candidate_high + epsilon)
            failures[divisor] |= dot_high < 0 or lhs**2 > rhs_square
    return failures


def controls(model):
    assert inverse([[25, 0], [0, 4]]) == [[Fraction(1, 25), 0], [0, Fraction(1, 4)]]
    kernel = model.gram([[4, 0], [0, 1]])
    descriptor = prepare(model, kernel, (0, 1), 1)
    assert upper(model, (4,), 1, descriptor)[0] == 16
    assert upper(model, (0,), 1, descriptor)[0] == 1
    assert all(witnesses(model, [1, 0], 1, (0, 1), [0], Fraction(1), descriptor).values())
    assert not any(witnesses(model, [1, 0], 1, (0, 1), [0], Fraction(0), descriptor).values())
    correlated = prepare(model, model.gram([[1, 1], [1, 0]]), (0, 1), 1)
    for x in range(-3, 4):
        for y in range(-3, 4):
            assert (x + y)**2 + x**2 <= upper(model, (x + y,), x*x + y*y, correlated)[0]


def case(model, frozen, matrix, sources, bias, epsilon):
    kernel = model.gram(matrix)
    order = frozen["order"]
    prepared = {count: prepare(model, kernel, order, count) for count in COUNTS}
    sums = {}
    evidence = []
    for source, row in zip(sources, frozen["rows"], strict=True):
        reference = [model.dot(weight, source) + offset for weight, offset in zip(matrix, bias, strict=True)]
        assert model.dot(reference, reference) == row["energy"]
        decisions = {}
        for bits in model.BITS:
            observed = row["modes"][str(bits)]
            delta = model.encoded(source, bits)
            energy = model.dot(delta, delta)
            for count in COUNTS:
                p = tuple(model.dot(matrix[index], delta) for index in order[:count])
                conditioned, remaining = upper(model, p, energy, prepared[count])
                assert conditioned >= observed["actual_error"]
                failure = witnesses(model, reference, epsilon, order, p, remaining, prepared[count])
                lower, plain, _, _ = observed["pilots"][str(count)]
                best = min(plain, conditioned)
                decisions[count, bits] = lower, plain, best, failure
            for divisor in model.TOLERANCES:
                exact = observed["exact"][str(divisor)]
                for count in COUNTS:
                    lower, plain, best, failure = decisions[count, bits]
                    tests = dict(
                        standard=model.sufficient(lower, plain, divisor),
                        conditional=model.sufficient(lower, best, divisor),
                        late_energy=model.sufficient(row["energy"], observed["coarse"], divisor),
                        late_and_pilot=model.sufficient(row["energy"], best, divisor),
                    )
                    assert all(not result or exact for result in tests.values())
                    group = sums.setdefault(f"{divisor}/{count}/{bits}", Counter())
                    for method, result in tests.items():
                        group[method] += result
                    group["strict_improvement"] += best < plain
                    assert not (failure[divisor] and tests["late_and_pilot"])
                    group["ambiguous_norm_model"] += exact and failure[divisor]
        evidence.append({f"{count}/{bits}": item for (count, bits), item in decisions.items()})
    return dict(summary=sums, controls=frozen["summary"], rows=evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model, frozen = parent()
    controls(model)
    spec = json.loads(model.PROTOCOL.read_text())
    matrix, sources, bias, epsilon, _ = model.captured(spec)
    result = case(model, frozen, matrix, sources, bias, epsilon)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    data = json.dumps(result, separators=(",", ":"), sort_keys=True).encode()
    args.output.write_bytes(gzip.compress(data, mtime=0))
    print("CONDITIONAL", json.dumps(result["summary"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
