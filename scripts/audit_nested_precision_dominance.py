"""Independent integer-grid and direct-product audit; imports no producer code."""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import struct


def nearest_grid(value, step):
    quotient, remainder = divmod(value, step)
    return step * (quotient + int(2 * remainder > step or (2 * remainder == step and quotient % 2)))


def source_oracle():
    rows = []
    for source in range(128, 256):
        fine, coarse = nearest_grid(source, 16), nearest_grid(source, 32)
        rows.append({"source_units": source, "bf16_word": 0x3F80 + source - 128,
                     "e4m3fn": {"code": 56 + (fine - 128) // 16, "decoded_units": fine},
                     "e5m2": {"code": 60 + (coarse - 128) // 32, "decoded_units": coarse},
                     "errors": [fine - source, coarse - source]})
    alphabet = {tuple(row["errors"]) for row in rows}
    formula = {(value, value) for value in range(-8, 9)}
    formula |= {(-value, 16 - value) for value in range(8)}
    formula |= {(value, value - 16) for value in range(8)}
    if alphabet != formula or len(alphabet) != 33:
        raise ValueError("The complete BF16 source does not have the claimed pair alphabet")
    return rows


def receivers():
    # Frozen independently of the producer's case declarations.
    return dict(zero=[[0]], scalar=[[3]], diagonal2=[[1, 0], [0, 2]],
                boundary=[[8, 1], [0, 8]], strict=[[10, 1], [0, 10]],
                fail=[[6, 1], [0, 6]], signed=[[6, -1], [0, 6]],
                sharpness=[[7, 1], [0, 7]],
                rank_deficient=[[1, 0, 1], [0, 1, 1]],
                diagonal3=[[1, 0, 0], [0, 2, 0], [0, 0, 3]],
                pairwise_only=[[10, 1, 0], [0, 10, 1], [0, 0, 10]])


def direct_loss(weights, error):
    return sum(sum(coefficient * value for coefficient, value in zip(row, error)) ** 2 for row in weights)


def enumerate_receiver(weights, sources):
    size = len(weights[0])
    matrix = [[sum(row[i] * row[j] for row in weights) for j in range(size)] for i in range(size)]
    representatives = {}
    for item in sources:
        representatives.setdefault(tuple(item["errors"]), item["source_units"])
    histogram = Counter()
    fingerprint = sha256()
    minimum = maximum = None
    extreme = {}
    for profile in product(sorted(representatives), repeat=size):
        fine = [pair[0] for pair in profile]
        coarse = [pair[1] for pair in profile]
        gap = direct_loss(weights, coarse) - direct_loss(weights, fine)
        histogram[gap] += 1
        fingerprint.update((json.dumps([fine, coarse, gap], separators=(",", ":")) + "\n").encode())
        if minimum is None or gap < minimum:
            minimum = gap
            extreme["minimum"] = [representatives[pair] for pair in profile]
        if maximum is None or gap > maximum:
            maximum = gap
            extreme["maximum"] = [representatives[pair] for pair in profile]
    margins = [matrix[i][i] - 8 * sum(abs(matrix[i][j]) for j in range(size) if j != i) for i in range(size)]
    universal = all(value >= 0 for value in margins)
    if universal != (minimum >= 0):
        raise ValueError("The analytic criterion disagrees with independently enumerated direct products")
    failed = next((i for i in range(size) if margins[i] < 0), None)
    witness = None
    if failed is not None:
        witness = [151 if j == failed else 192 + 8 * ((matrix[failed][j] > 0) - (matrix[failed][j] < 0))
                   for j in range(size)]
        fine = [nearest_grid(value, 16) - value for value in witness]
        coarse = [nearest_grid(value, 32) - value for value in witness]
        if direct_loss(weights, coarse) - direct_loss(weights, fine) != 32 * margins[failed]:
            raise ValueError("The constructive failed-row source has an incorrect gap")
    return {"weights": weights, "gram": matrix, "row_margins": margins,
            "universal_dominance": universal,
            "pairwise_all_pass": all(matrix[i][i] >= 8 * abs(matrix[i][j]) and matrix[j][j] >= 8 * abs(matrix[i][j])
                                     for i in range(size) for j in range(i + 1, size)),
            "failed_row": failed, "constructive_source_units": witness,
            "profiles": sum(histogram.values()),
            "gap_histogram": {str(key): histogram[key] for key in sorted(histogram)},
            "profile_sha256": fingerprint.hexdigest(), "minimum_gap_numerator": minimum,
            "maximum_gap_numerator": maximum, "extreme_sources": extreme}


def native_oracle():
    weights = [[(-1) ** bin(row & (column % 128)).count("1") for column in range(256)] for row in range(128)]
    source = [151 if index == 0 else 200 if index == 128 else 192 for index in range(256)]
    paths = {"reference": source, "e4m3fn": [nearest_grid(value, 16) for value in source],
             "e5m2": [nearest_grid(value, 32) for value in source]}
    outputs = {}
    encoded = {}
    for name, vector in paths.items():
        # This bounds every product, partial sum and merge in the stated graph.
        if max(sum(abs(weight * value) for weight, value in zip(row, vector)) for row in weights) >= 2**17:
            raise ValueError("Exact FP32 numerator premise failed")
        outputs[name] = [sum(weight * value for weight, value in zip(row, vector)) for row in weights]
        encoded[name] = [struct.unpack("<I", struct.pack("<f", value / 128))[0] for value in outputs[name]]
    errors = {name: sum((value - reference) ** 2 for value, reference in zip(outputs[name], outputs["reference"]))
              for name in ("e4m3fn", "e5m2")}
    if errors != {"e4m3fn": 28800, "e5m2": 128}:
        raise ValueError("The native witness has the wrong squared errors")
    record = {"shape": [128, 256], "source_units": source,
              "weight_rule": "(-1)^popcount(row & (column mod128))",
              "weight_bytes_sha256": sha256(bytes(value & 255 for row in weights for value in row)).hexdigest(),
              "reference": {"issue_k": 128, "output_words": encoded["reference"]}}
    for name, step, first_code in [("e4m3fn", 16, 56), ("e5m2", 32, 60)]:
        record[name] = {"codes": [first_code + (value - 128) // step for value in paths[name]],
                        "decoded_units": paths[name], "issue_k": 256, "output_words": encoded[name]}
    return record


def validate(actual, expected):
    if set(actual) != set(expected):
        raise ValueError("Evidence member set differs")
    for name, record in expected.items():
        if actual[name] != record:
            raise ValueError(f"Independent evidence mismatch: {name}")


def audit(directory, protocol):
    sources = source_oracle()
    records = {name: enumerate_receiver(weights, sources) for name, weights in receivers().items()}
    profiles = sum(record["profiles"] for record in records.values())
    if profiles != 114411:
        raise ValueError("The frozen complete profile count changed")
    expected = {"scalar-sources.json": sources, "receivers.json": records, "native.json": native_oracle(),
                "summary.json": {"protocol_sha256": protocol, "source_values": 128,
                                 "pair_alphabet": [list(pair) for pair in sorted({tuple(row["errors"]) for row in sources})],
                                 "receivers": 11, "profiles": profiles, "criterion_matches": True}}
    actual = {name: json.loads((directory / name).read_text()) for name in expected}
    validate(actual, expected)
    rejected = []
    for fault in ["missing_source", "false_sharpness", "histogram", "pairwise_full_pass", "native_word"]:
        corrupted = deepcopy(actual)
        if fault == "missing_source":
            corrupted["scalar-sources.json"].pop()
        elif fault == "false_sharpness":
            corrupted["receivers.json"]["sharpness"]["universal_dominance"] = True
        elif fault == "histogram":
            corrupted["receivers.json"]["zero"]["gap_histogram"]["0"] -= 1
        elif fault == "pairwise_full_pass":
            corrupted["receivers.json"]["pairwise_only"]["universal_dominance"] = True
        else:
            corrupted["native.json"]["e4m3fn"]["output_words"][0] ^= 1
        try:
            validate(corrupted, expected)
        except ValueError as error:
            rejected.append({"fault": fault, "reason": str(error)})
        else:
            raise ValueError(f"The auditor accepted malformed evidence: {fault}")
    return {"status": "PASSED", "protocol_sha256": protocol, "source_values": 128, "pair_states": 33,
            "receivers": 11, "profiles": profiles, "native_outputs_per_path": 128,
            "native_sse_numerators": {"e4m3fn": 28800, "e5m2": 128}, "sse_denominator": 16384,
            "pairwise_composition_counterexample": records["pairwise_only"], "rejected_faults": rejected,
            "scope": "Finite normal source, same receiver, exact real error and specified exact FP32 witness; no energy claim"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    try:
        report = audit(args.directory, args.protocol_sha256)
    except Exception as error:
        (args.directory / "audit-failure.json").write_text(json.dumps({"type": type(error).__name__, "message": str(error)}) + "\n")
        raise
    (args.directory / "audit.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ["status", "source_values", "pair_states", "receivers", "profiles"]}))


if __name__ == "__main__":
    main()
