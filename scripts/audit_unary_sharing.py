"""Independent integer-polynomial replay of the finite unary sharing evidence."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path


def polynomial_word(a: int, k: int, modulus: int) -> int:
    raw = 0
    for bit in range(k.bit_length()):
        if (k >> bit) & 1:
            raw ^= a << bit
    while raw.bit_length() >= modulus.bit_length():
        raw ^= modulus << (raw.bit_length() - modulus.bit_length())
    return raw


def multiply_factors(factors: list[dict[int, int]]) -> dict[int, int]:
    """Dense integer-polynomial product with an explicit signed exponent origin."""
    coefficients, origin = [1], 0
    for factor in factors:
        lower, upper = min(factor), max(factor)
        result = [0] * (len(coefficients) + upper - lower)
        for index, coefficient in enumerate(coefficients):
            for exponent, weight in factor.items():
                result[index + exponent - lower] += coefficient * weight
        coefficients, origin = result, origin + lower
    return {index + origin: coefficient for index, coefficient in enumerate(coefficients)
            if coefficient}


def decoded(value: dict) -> Fraction:
    exact = Fraction(value["numerator"], value["denominator"])
    assert float(exact) == value["decimal"]
    return exact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    assert report["status"] == "complete"
    fields, pair_count = {}, 0
    for field in report["field_checks"]:
        q, modulus = field["size"], field["polynomial"]
        rows = [tuple(polynomial_word(a, k, modulus) ^ b for k in range(q))
                for a in range(q) for b in range(q)]
        assert len(rows) == field["seed_pairs"] == q * q
        for i in range(q):
            for j in range(i):
                observed = Counter((row[i], row[j]) for row in rows)
                assert observed == {(a, b): 1 for a in range(q) for b in range(q)}
                pair_count += 1
        assert field["lane_pairs"] == q * (q - 1) // 2
        fields[q] = rows
    checked_bins = 0
    for case in report["cases"]:
        q, length = case["size"], case["length"]
        counts, weights, signs = case["counts"], case["thresholds"], case["signs"]
        assert len(counts) == len(weights) == len(signs) == q
        assert all(0 <= count <= length for count in counts)
        assert all(0 <= weight <= q for weight in weights)
        assert all(sign in (-1, 1) for sign in signs)
        reference = sum(Fraction(c * w * s, length * q)
                        for c, w, s in zip(counts, weights, signs))
        assert decoded(case["reference"]) == reference
        factors = {"affine_fresh": [], "common_fresh": [], "independent": []}
        for mode, rows in (("affine_fresh", fields[q]),
                           ("common_fresh", [tuple([u] * q) for u in range(q)])):
            for t in range(length):
                histogram = dict(Counter(
                    sum(signs[k] for k in range(q) if t < counts[k] and row[k] < weights[k])
                    for row in rows))
                assert histogram == dict(case["cycle_histograms"][mode][t])
                factors[mode].append(histogram)
        for c, w, s in zip(counts, weights, signs):
            factors["independent"].extend(
                [{key: value for key, value in ((0, q - w), (s, w)) if value}] * c)
        replay = {mode: multiply_factors(terms) for mode, terms in factors.items()}
        replay["affine_reused"] = dict(Counter(
            sum(signs[k] * counts[k] for k in range(q) if row[k] < weights[k])
            for row in fields[q]))
        for mode, histogram in replay.items():
            result = case["outcomes"][mode]
            assert histogram == dict(result["histogram"])
            total = sum(histogram.values())
            mean = sum(Fraction(value * count, length * total)
                       for value, count in histogram.items())
            variance = sum(Fraction(count, total) * (Fraction(value, length) - mean) ** 2
                           for value, count in histogram.items())
            failed = sum(count for value, count in histogram.items()
                         if abs(Fraction(value, length) - reference) > 1)
            assert mean == reference == decoded(result["mean"])
            assert variance == decoded(result["variance"])
            assert Fraction(failed, total) == decoded(result["absolute_tail_over_one"])
            checked_bins += len(histogram)
        # Replay the deterministic comparator cycle by cycle, not by its closed form.
        balanced = 0
        for c, w, s in zip(counts, weights, signs):
            phase = q // 2
            for _ in range(c):
                phase += w
                if phase >= q:
                    balanced += s
                    phase -= q
        assert Fraction(balanced, length) == decoded(case["balanced_prefix"])
        assert Fraction(balanced, length) - reference == decoded(case["balanced_error"])
    for row in report["one_cycle"]:
        q = row["size"]
        histogram = dict(Counter(sum(u < q // 2 for u in values) for values in fields[q]))
        assert histogram == dict(row["histogram"])
        assert decoded(row["variance"]) == Fraction(q, 4)
        assert decoded(row["endpoint_probability"]) == Fraction(1, q)
        assert decoded(row["iid_endpoint_probability"]) == Fraction(2, 2 ** q)
    prefix_records = report["thermometer"]["records"]
    mismatches = 0
    for row in prefix_records:
        length, count, stop = row["length"], row["count"], row["stop"]
        stream = [int(t < count) for t in range(length)]
        original = Fraction(sum(stream), length)
        prefix = sum(stream[:stop])
        fixed, rescaled = Fraction(prefix, length), Fraction(prefix, stop)
        rebuilt = sum(int(t < (2 * count * stop + length) // (2 * length)) for t in range(stop))
        assert fixed - original == decoded(row["fixed_error"])
        assert rescaled - original == decoded(row["renormalized_error"])
        assert Fraction(rebuilt, stop) == decoded(row["new_encoding"])
        assert row["renormalized_equals_new"] == (prefix == rebuilt)
        mismatches += prefix != rebuilt
    assert mismatches == report["thermometer"]["renormalized_not_new"]
    print(json.dumps({"status": "complete", "cases": len(report["cases"]),
                      "joint_lane_checks": pair_count, "distribution_bins": checked_bins,
                      "prefix_cases": len(prefix_records), "prefix_mismatches": mismatches,
                      "outcomes": [{"size": case["size"], "name": case["name"],
                                    "variances": {mode: result["variance"]["decimal"]
                                                  for mode, result in case["outcomes"].items()},
                                    "balanced_error": case["balanced_error"]["decimal"]}
                                   for case in report["cases"]]}))


if __name__ == "__main__":
    main()
