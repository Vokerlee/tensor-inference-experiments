"""Finite receiving-error ordering for a declared BF16 normal source domain.

No device timing or energy model is implemented. Both FP8 actions use the
same decoded receiving matrix and nearest ties-to-even reconstruction.
"""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import struct


CASES = {
    "zero": [[0]],
    "scalar": [[3]],
    "diagonal2": [[1, 0], [0, 2]],
    "boundary": [[8, 1], [0, 8]],
    "strict": [[10, 1], [0, 10]],
    "fail": [[6, 1], [0, 6]],
    "signed": [[6, -1], [0, 6]],
    "sharpness": [[7, 1], [0, 7]],
    "rank_deficient": [[1, 0, 1], [0, 1, 1]],
    "diagonal3": [[1, 0, 0], [0, 2, 0], [0, 0, 3]],
    "pairwise_only": [[10, 1, 0], [0, 10, 1], [0, 0, 10]],
}


def positive_codebook(name):
    """Decode every positive finite code, including gradual subnormals."""
    fraction_bits, bias = {"e4m3fn": (3, 7), "e5m2": (2, 15)}[name]
    result = {}
    for code in range(128):
        exponent, fraction = divmod(code, 1 << fraction_bits)
        if (name == "e4m3fn" and code == 127) or (name == "e5m2" and exponent == 31):
            continue
        numerator = fraction if exponent == 0 else (1 << fraction_bits) + fraction
        power = (1 if exponent == 0 else exponent) - bias - fraction_bits
        result[code] = numerator * Fraction(1 << max(power, 0), 1 << max(-power, 0))
    return result


def scalar_sources():
    books = {name: positive_codebook(name) for name in ("e4m3fn", "e5m2")}
    records = []
    for units in range(128, 256):
        source = Fraction(units, 128)
        record = {"source_units": units, "bf16_word": 0x3F80 + units - 128}
        for name, book in books.items():
            code = min(book, key=lambda value: (abs(book[value] - source), value & 1, value))
            decoded = book[code] * 128
            if decoded.denominator != 1:
                raise ValueError("The declared normal source must decode to integral source units")
            record[name] = {"code": code, "decoded_units": int(decoded)}
        record["errors"] = [record[name]["decoded_units"] - units for name in books]
        records.append(record)
    return records


def gram(weights):
    columns = list(zip(*weights))
    return [[sum(a * b for a, b in zip(left, right)) for right in columns] for left in columns]


def loss(matrix, error):
    return sum(error[i] * matrix[i][j] * error[j] for i in range(len(error)) for j in range(len(error)))


def row_margins(matrix):
    return [row[i] - 8 * sum(abs(value) for j, value in enumerate(row) if j != i)
            for i, row in enumerate(matrix)]


def receiver_record(weights, sources):
    matrix = gram(weights)
    representatives = {}
    for record in sources:
        representatives.setdefault(tuple(record["errors"]), record["source_units"])
    alphabet = sorted(representatives)
    histogram = Counter()
    fingerprint = sha256()
    minimum = maximum = None
    extreme_sources = {}
    for pairs in product(alphabet, repeat=len(matrix)):
        fine, coarse = (list(values) for values in zip(*pairs))
        gap = loss(matrix, coarse) - loss(matrix, fine)
        fingerprint.update((json.dumps([fine, coarse, gap], separators=(",", ":")) + "\n").encode())
        histogram[gap] += 1
        if minimum is None or gap < minimum:
            minimum = gap
            extreme_sources["minimum"] = [representatives[pair] for pair in pairs]
        if maximum is None or gap > maximum:
            maximum = gap
            extreme_sources["maximum"] = [representatives[pair] for pair in pairs]
    margins = row_margins(matrix)
    failed = next((i for i, margin in enumerate(margins) if margin < 0), None)
    witness = None
    if failed is not None:
        witness = [151 if j == failed else 192 + 8 * ((matrix[failed][j] > 0) - (matrix[failed][j] < 0))
                   for j in range(len(matrix))]
    pairs_pass = all(matrix[i][i] >= 8 * abs(matrix[i][j]) and matrix[j][j] >= 8 * abs(matrix[i][j])
                     for i in range(len(matrix)) for j in range(i + 1, len(matrix)))
    return {"weights": weights, "gram": matrix, "row_margins": margins,
            "universal_dominance": all(value >= 0 for value in margins),
            "pairwise_all_pass": pairs_pass, "failed_row": failed,
            "constructive_source_units": witness, "profiles": sum(histogram.values()),
            "gap_histogram": {str(key): histogram[key] for key in sorted(histogram)},
            "profile_sha256": fingerprint.hexdigest(), "minimum_gap_numerator": minimum,
            "maximum_gap_numerator": maximum, "extreme_sources": extreme_sources}


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def native_outputs(weights, units, split):
    words = []
    for row in weights:
        partials = []
        for start in range(0, 256, split):
            accumulator = f32(0)
            for weight, value in zip(row[start:start + split], units[start:start + split]):
                accumulator = f32(accumulator + f32(weight * (value / 128)))
            partials.append(accumulator)
        result = f32(0)
        for partial in partials:
            result = f32(result + partial)
        words.append(struct.unpack("<I", struct.pack("<f", result))[0])
    return {"issue_k": split, "output_words": words}


def native_record(sources):
    weights = [[1 if (row & (column % 128)).bit_count() % 2 == 0 else -1
                for column in range(256)] for row in range(128)]
    source = [192] * 256
    source[0], source[128] = 151, 200
    table = {record["source_units"]: record for record in sources}
    result = {"shape": [128, 256], "source_units": source,
              "weight_rule": "(-1)^popcount(row & (column mod128))",
              "weight_bytes_sha256": sha256(bytes(value & 255 for row in weights for value in row)).hexdigest(),
              "reference": native_outputs(weights, source, 128)}
    for name in ("e4m3fn", "e5m2"):
        units = [table[value][name]["decoded_units"] for value in source]
        result[name] = {"codes": [table[value][name]["code"] for value in source],
                        "decoded_units": units, **native_outputs(weights, units, 256)}
    return result


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sources = scalar_sources()
    write_json(args.output / "scalar-sources.json", sources)
    records = {name: receiver_record(weights, sources) for name, weights in CASES.items()}
    write_json(args.output / "receivers.json", records)
    write_json(args.output / "native.json", native_record(sources))
    summary = {"protocol_sha256": args.protocol_sha256, "source_values": len(sources),
               "pair_alphabet": sorted({tuple(record["errors"]) for record in sources}),
               "receivers": len(records), "profiles": sum(item["profiles"] for item in records.values()),
               "criterion_matches": all(item["universal_dominance"] == (item["minimum_gap_numerator"] >= 0)
                                        for item in records.values())}
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, sort_keys=True))
    if not summary["criterion_matches"]:
        raise ValueError("The exact finite criterion disagrees with enumeration; evidence retained")


if __name__ == "__main__":
    main()
