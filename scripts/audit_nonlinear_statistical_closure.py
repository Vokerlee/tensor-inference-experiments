"""Independent exact word-cell and finite-population audit; no candidate imports."""

import argparse
from bisect import bisect_left
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import resource
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/nonlinear-statistical-closure-20261215/protocol.json"
PROTOCOL_SHA = "a3202a4d751946e3951283f316e75d48a00cf58aa3998ec1b4f8b485b71eea3d"
SOURCE_PATHS = (
    "scripts/probe_nonlinear_statistical_closure.py",
    "scripts/audit_nonlinear_statistical_closure.py",
    "scripts/check_nonlinear_statistical_closure.py",
    ".github/workflows/nonlinear-statistical-closure.yml",
    "scripts/research_log_capsule.py",
    "data/nonlinear-statistical-closure-20261215/protocol.json",
)
F = Fraction


def binary_value(word, fraction_bits, exponent_bits, bias):
    fraction = word % (1 << fraction_bits)
    exponent = (word >> fraction_bits) % (1 << exponent_bits)
    assert exponent != (1 << exponent_bits) - 1
    unsigned = (F(fraction) * F(2) ** (1 - bias - fraction_bits) if exponent == 0
                else F((1 << fraction_bits) + fraction) * F(2) ** (exponent - bias - fraction_bits))
    return -unsigned if word >> (fraction_bits + exponent_bits) else unsigned


# Independent full positive E4 codebook. Exponent15's last code is NaN.
LEVELS = [F(code, 512) if code < 8 else
          F(1 + F(code % 8, 8)) * F(2) ** (code // 8 - 7) for code in range(127)]


@lru_cache(maxsize=4)
def native_cell(x):
    absolute = abs(x)
    positive = next(w for w in range(0x4000, 0x4200)
                    if binary_value(w, 7, 8, 127) == absolute)
    bf16 = positive | (0x8000 if x < 0 else 0)
    normalized_word = (bf16 << 16) + (5 << 23)
    normalized = binary_value(normalized_word, 23, 8, 127)
    assert normalized == x * 32
    matches = []
    for code in range(1, 126):
        lower = (LEVELS[code - 1] + LEVELS[code]) / 2
        upper = (LEVELS[code] + LEVELS[code + 1]) / 2
        if lower < abs(normalized) < upper:
            matches.append(code)
    assert len(matches) == 1, "Expected a unique strict nearest E4 cell"
    code = matches[0] | (128 if x < 0 else 0)
    decoded = (-1 if x < 0 else 1) * LEVELS[matches[0]] / 32
    return {"source": str(x), "bf16": bf16, "normalized": str(normalized),
            "normalized_fp32": normalized_word, "e4": code,
            "decoded": str(decoded), "error": str(decoded - x)}


def signs_from_ordinal(ordinal, width):
    return [1 if ordinal & (1 << shift) else -1 for shift in range(width - 1, -1, -1)]


def menus(width):
    if width <= 4:
        return [signs_from_ordinal(i, width) for i in range(1 << width)]
    return [[1] * width, [(-1) ** i for i in range(width)]]


def string_matrix(matrix):
    return [[str(value) for value in row] for row in matrix]


def weighted_moment(values, weights):
    width = len(values[0])
    return [[sum((p * row[i] * row[j] for p, row in zip(weights, values)), F(0))
             for j in range(width)] for i in range(width)]


def enumerate_reference(width, vector, name, first):
    rows, values, residuals, weights = [], [], [], []
    alpha = F(width - 1, 128**2)
    balanced_population = comb(width, width // 2)
    for ordinal in range(1 << width):
        t = signs_from_ordinal(ordinal, width)
        balanced = t.count(1) == width // 2
        mass = (1 - alpha) / (1 << width) + (alpha / balanced_population if balanced else 0)
        for z in (-1, 1):
            x = [F(vector[i] * (128 * t[i] - z), 16) for i in range(width)]
            cells = [native_cell(value) for value in x]
            error = [F(cell["decoded"]) - value for cell, value in zip(cells, x)]
            assert error == [F(v * z, 16) for v in vector]
            assert 7 < max(map(abs, x)) <= 14, "Minimal containing POT scale"
            rows.append({"family": name, "T": t, "Z": z, "probability": str(mass / 2),
                         "scale_exponent": -5, "source_bf16": [c["bf16"] for c in cells],
                         "normalized_fp32": [c["normalized_fp32"] for c in cells],
                         "e4_codes": [c["e4"] for c in cells], "errors": [str(e) for e in error]})
            weights.append(mass / 2)
            values.append(x)
            residuals.append(error)
    source_matrix = weighted_moment(values, weights)
    error_matrix = weighted_moment(residuals, weights)
    mean = [sum((p * row[i] for p, row in zip(weights, values)), F(0)) for i in range(width)]
    marginals = [{str(q): str(sum((p for p, row in zip(weights, values) if row[i] == q), F(0)))
                  for q in map(lambda n: F(n, 16), (-129, -127, 127, 129))} for i in range(width)]
    assert sum(weights) == 1 and mean == [0] * width
    assert all(F(p) == F(1, 4) for marginal in marginals for p in marginal.values())
    assert source_matrix == [[F(16385, 256) if i == j else F(0)
                              for j in range(width)] for i in range(width)]
    assert error_matrix == [[F(vector[i] * vector[j], 256)
                             for j in range(width)] for i in range(width)]
    ones = sum((p * sum(error) ** 2 for p, error in zip(weights, residuals)), F(0))
    matched = sum((p * sum(vector[i] * error[i] for i in range(width)) ** 2
                   for p, error in zip(weights, residuals)), F(0))
    result = {"id": name, "width": width, "signs": vector, "mixing": str(alpha),
              "first_record": first, "records": len(rows), "mass": "1", "mean": list(map(str, mean)),
              "source_second": string_matrix(source_matrix), "error_second": string_matrix(error_matrix),
              "marginals": marginals, "ones_loss": str(ones), "matched_loss": str(matched)}
    return result, rows


def binomial_reference(width, vector):
    half = width // 2
    population = comb(width, half)
    counts = [comb(width - 2, half - 2), comb(width - 2, half - 1),
              comb(width - 2, half - 1), comb(width - 2, half)]
    assert sum(counts) == population
    one_positive = counts[0] + counts[1]
    assert one_positive * 2 == population
    balanced_pair = F(counts[0] - counts[1] - counts[2] + counts[3], population)
    mixture = F(width - 1, 16384)
    pair = mixture * balanced_pair  # Independent signs have zero cross moment.
    source_off = 64 * pair + F(1, 256)
    assert pair == F(-1, 16384) and source_off == 0
    return {"width": width, "signs": vector, "population": population,
            "one_positive": one_positive, "pair_counts_pp_pm_mp_mm": counts,
            "mixing": str(mixture), "T_off_diagonal": str(pair),
            "source_diagonal": "16385/256", "source_off_diagonal_per_sign": str(source_off),
            "error_diagonal": "1/256", "error_off_diagonal_per_sign": "1/256",
            "ones_loss": str(sum(F(u * v, 256) for u in vector for v in vector)),
            "matched_loss": str(F(width * width, 256)),
            "independent_source_ones_loss": str(F(width, 256)),
            "independent_source_matched_loss": str(F(width, 256)),
            "scope": "Exact binomial moments, not full support enumeration"}


def decoder_reference(fixture):
    y = [[F(value) for value in row] for row in fixture["sources"]]
    q = [[F(3, 2) * (1 if value > 0 else -1) for value in row] for row in y]
    def cross(a, b):
        return [[sum(a[k][i] * b[k][j] for k in range(4)) / 4 for j in range(2)] for i in range(2)]
    cy, cq, cqy = cross(y, y), cross(q, q), cross(q, y)
    assert cy == [[F(5, 2), 0], [0, F(5, 2)]] and cq == [[F(9, 4), 0], [0, F(9, 4)]]
    gain = [[entry / F(5, 2) for entry in row] for row in cqy]
    decoder = [[cqy[j][i] / F(9, 4) for j in range(2)] for i in range(2)]
    assert gain == [[F(v) for v in row] for row in fixture["expected_B"]]
    assert decoder == [[F(v) for v in row] for row in fixture["decoder"]]
    recovered = [[sum(decoder[i][j] * row[j] for j in range(2)) for i in range(2)] for row in q]
    assert recovered == y
    for coordinate in range(2):
        for level in (F(-3, 2), F(3, 2)):
            cell = [y[k][coordinate] for k in range(4) if q[k][coordinate] == level]
            assert sum(cell) / len(cell) == level
        for point, quantized in zip(y, q):
            assert abs(point[coordinate] - quantized[coordinate]) == min(
                abs(point[coordinate] - level) for level in (F(-3, 2), F(3, 2)))
    partitions = []
    scalar_values = sorted(row[0] for row in y)
    for cut in range(1, 4):
        cells = (scalar_values[:cut], scalar_values[cut:])
        centers = [sum(cell) / len(cell) for cell in cells]
        cost = sum(sum(t*t for t in cell) - sum(cell)**2 / len(cell) for cell in cells) / 4
        assert cost == F(fixture["scalar_ordered_partition_MSE"][cut - 1])
        partitions.append({"split": cut, "centers": list(map(str, centers)), "mse": str(cost)})
    identity_loss = sum(sum((a-b)**2 for a, b in zip(row, out)) for row, out in zip(y, q)) / 4
    assert identity_loss == F(1, 2)
    return {"source": string_matrix(y), "quantized": string_matrix(q),
            "source_second": string_matrix(cy), "quantized_second": string_matrix(cq),
            "cross_quantized_source": string_matrix(cqy), "gain": string_matrix(gain),
            "decoder": string_matrix(decoder), "recovered": string_matrix(recovered),
            "identity_mse": str(identity_loss), "decoded_mse": "0", "scalar_partitions": partitions}


def stochastic_reference():
    scalars = []
    for numerator in (127, 129):
        source = F(numerator, 16)
        normalized = source * 32
        higher = bisect_left(LEVELS, normalized)
        lower_value, upper_value = LEVELS[higher - 1] / 32, LEVELS[higher] / 32
        gap = upper_value - lower_value
        p = (source - lower_value) / gap
        n = p * 65536
        assert n.denominator == 1
        variance = (1-p)*(lower_value-source)**2 + p*(upper_value-source)**2
        scalars.append({"probability": str(p), "count": int(n), "gap": str(gap), "variance": str(variance)})
    pairs = []
    reversed_words = [int(format(word, "016b")[::-1], 2) for word in range(65536)]
    for left in scalars:
        for right in scalars:
            n, m = left["count"], right["count"]
            successes = sum(1 for word, reverse in enumerate(reversed_words)
                            if word >= 65536-n and reverse >= 65536-m)
            covariance = F(successes, 65536) - F(n, 65536)*F(m, 65536)
            assert covariance == 0
            pairs.append({"counts": [n, m], "joint_successes": successes, "covariance": str(covariance)})
    assert [s["variance"] for s in scalars] == ["7/256", "15/256"]
    return {"scalars": scalars, "pairs": pairs, "average_variance": "11/256",
            "scope": "Stipulated finite threshold law; not native GPU conformance"}


def compare(results, rows, expected_results, expected_rows):
    assert rows == expected_rows, "Complete source/word/probability records disagree"
    assert results == expected_results, "Independently regenerated scientific results disagree"


def verify(directory, protocol_sha, *, capture=False):
    started = time.monotonic()
    raw_protocol = PROTOCOL.read_bytes()
    assert protocol_sha == PROTOCOL_SHA == sha256(raw_protocol).hexdigest()
    protocol = json.loads(raw_protocol)
    report = json.loads((directory / "report.json").read_text())
    assert report["schema"] == 1 and report["protocol_sha256"] == PROTOCOL_SHA
    assert report["revision"] == subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    assert report["source_sha256"] == {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCE_PATHS}
    expected_rows, families = [], []
    for width in protocol["fixtures"]["finite_laws"]["dimensions"]:
        for index, vector in enumerate(menus(width)):
            family, rows = enumerate_reference(width, vector, f"k{width}-v{index}", len(expected_rows))
            families.append(family)
            expected_rows.extend(rows)
    scalar_values = [F(s) for s in protocol["fixtures"]["native"]["source_values"]]
    native = [native_cell(x) for x in scalar_values]
    expected = {
        "native": native, "finite": families,
        "large": [binomial_reference(width, vector) for width in (128, 256) for vector in menus(width)],
        "decoder": decoder_reference(protocol["fixtures"]["decoder"]),
        "stochastic": stochastic_reference(),
        "independent": {"source_mean": "0", "source_second": str(sum(x*x for x in scalar_values)/4),
                        "error_mean": str(sum(F(c["error"]) for c in native)/4),
                        "error_second": str(sum(F(c["error"])**2 for c in native)/4),
                        "cross_coordinate_moments": "0 by declared product law"},
        "total_records": len(expected_rows),
    }
    actual_rows = [json.loads(line) for line in (directory / "cases.jsonl").read_text().splitlines()]
    compare(report["results"], actual_rows, expected, expected_rows)
    summary = {"status": "pass", "families": len(families), "records": len(expected_rows),
               "native_scalar_cells": len(native), "large_binomial_cases": 4,
               "decoder_identity_mse": expected["decoder"]["identity_mse"],
               "decoder_optimal_mse": expected["decoder"]["decoded_mse"],
               "all_scientific_fields_independently_recomputed": True,
               "general_hull_proof_executed": False,
               "wall_seconds": time.monotonic()-started,
               "peak_rss_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    return (summary, (expected, expected_rows)) if capture else summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    result = verify(args.directory, args.protocol_sha256)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
