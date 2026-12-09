"""Exhaustive shared-stream covariance, temporal reuse and prefix-stop gate."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

from experiment_evidence import source_provenance
from unary_sharing import (
    affine_words, balanced_prefix_value, fresh_stream_histogram,
    independent_histogram, moments, reference_value, reused_stream_histogram,
    tail_probability, variance_laws,
)

ROOT = Path(__file__).resolve().parents[1]


def ratio(value: Fraction) -> dict[str, int | float]:
    return {"numerator": value.numerator, "denominator": value.denominator,
            "decimal": float(value)}


def serialized_histogram(histogram: dict[int, int]) -> list[list[int]]:
    return [[value, count] for value, count in sorted(histogram.items())]


def check_field(words: list[tuple[int, ...]], size: int) -> int:
    checked = 0
    for first in range(size):
        for second in range(first + 1, size):
            pairs = Counter((row[first], row[second]) for row in words)
            assert len(pairs) == size * size and set(pairs.values()) == {1}
            checked += 1
    return checked


def thermometer_gate() -> dict:
    # Fixed weight stream of ones isolates encoding/decoder semantics exactly.
    records = []
    for length in (4, 8, 16, 32):
        for count in range(length + 1):
            for stop in range(1, length + 1):
                original = Fraction(count, length)
                fixed = Fraction(min(count, stop), length)
                renormalized = Fraction(min(count, stop), stop)
                newly_encoded = Fraction((2 * count * stop + length) // (2 * length), stop)
                assert original - fixed == Fraction(max(count - stop, 0), length)
                records.append({"length": length, "count": count, "stop": stop,
                                "fixed_error": ratio(fixed - original),
                                "renormalized_error": ratio(renormalized - original),
                                "new_encoding": ratio(newly_encoded),
                                "renormalized_equals_new": renormalized == newly_encoded})
    return {"records": records,
            "renormalized_not_new": sum(not row["renormalized_equals_new"] for row in records)}


def analyze_case(name: str, counts: list[int], thresholds: list[int], signs: list[int],
                 size: int, length: int, words: list[tuple[int, ...]]) -> dict:
    reference = reference_value(counts, thresholds, signs, size, length)
    common = [tuple([value] * len(counts)) for value in range(size)]
    affine_hist, affine_cycles = fresh_stream_histogram(words, counts, thresholds, signs, length)
    common_hist, common_cycles = fresh_stream_histogram(common, counts, thresholds, signs, length)
    histograms = {
        "independent": independent_histogram(counts, thresholds, signs, size),
        "affine_fresh": affine_hist, "common_fresh": common_hist,
        "affine_reused": reused_stream_histogram(words, counts, thresholds, signs),
    }
    laws = variance_laws(counts, thresholds, signs, size, length)
    outcomes = {}
    for mode, histogram in histograms.items():
        mean, variance = moments(histogram, length)
        assert mean == reference and variance == laws[mode]
        outcomes[mode] = {
            "mean": ratio(mean), "variance": ratio(variance),
            "absolute_tail_over_one": ratio(tail_probability(histogram, length, reference, Fraction(1))),
            "histogram": serialized_histogram(histogram),
        }
    balanced = balanced_prefix_value(counts, thresholds, signs, size, length)
    assert abs(balanced - reference) <= Fraction(len(counts), 2 * length)
    return {"name": name, "size": size, "length": length, "counts": counts,
            "thresholds": thresholds, "signs": signs, "reference": ratio(reference),
            "balanced_prefix": ratio(balanced), "balanced_error": ratio(balanced - reference),
            "outcomes": outcomes,
            "cycle_histograms": {"affine_fresh": list(map(serialized_histogram, affine_cycles)),
                                 "common_fresh": list(map(serialized_histogram, common_cycles))}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    destination = args.output.resolve()
    destination.relative_to(ROOT / "results")
    provenance = source_provenance(ROOT, ("unary_sharing.py", Path(__file__).name,
                                         "experiment_evidence.py", "array_evidence_audit.py"))
    destination.mkdir(parents=True, exist_ok=False)
    records, field_checks, one_cycle = [], [], []
    for size, polynomial in ((4, 0b111), (16, 0b10011)):
        words = affine_words(size, polynomial)
        field_checks.append({"size": size, "polynomial": polynomial,
                             "seed_pairs": len(words), "lane_pairs": check_field(words, size)})
        length = size
        cases = (
            ("aligned", [length] * size, [size // 2] * size, [1] * size),
            ("balanced_signs", [length] * size, [size // 2] * size,
             [1 if k < size // 2 else -1 for k in range(size)]),
            ("varying_counts", [(3 * k + 1) % (length + 1) for k in range(size)],
             [size // 2] * size, [1] * size),
            ("mixed", [(5 * k + 2) % (length + 1) for k in range(size)],
             [(7 * k + 1) % (size + 1) for k in range(size)],
             [1 if k % 3 else -1 for k in range(size)]),
        )
        for name, counts, thresholds, signs in cases:
            records.append(analyze_case(name, counts, thresholds, signs, size, length, words))
        # A full-field affine map gives a particularly clear non-iid tail.
        histogram = dict(Counter(sum(value < size // 2 for value in row) for row in words))
        mean, variance = moments(histogram, 1)
        endpoint = Fraction(histogram.get(0, 0) + histogram.get(size, 0), len(words))
        assert mean == Fraction(size, 2) and variance == Fraction(size, 4)
        assert endpoint == Fraction(1, size)
        one_cycle.append({"size": size, "histogram": serialized_histogram(histogram),
                          "variance": ratio(variance), "endpoint_probability": ratio(endpoint),
                          "iid_endpoint_probability": ratio(Fraction(2, 2 ** size))})
    report = {"status": "complete", **provenance, "field_checks": field_checks,
              "cases": records, "one_cycle": one_cycle, "thermometer": thermometer_gate(),
              "scope": "Exact declared finite seed models; no model, PaYN reproduction, timing or energy claim."}
    (destination / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": "complete", "cases": len(records),
                      "field_lane_pairs": sum(row["lane_pairs"] for row in field_checks),
                      "thermometer_cases": len(report["thermometer"]["records"]),
                      "prefix_not_new": report["thermometer"]["renormalized_not_new"]}))


if __name__ == "__main__":
    main()
