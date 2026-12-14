"""Full dense IEEE binary32 matvecs for fixed BF16 feasibility families."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import struct
import traceback


PATHS = ("scripts/probe_dense_feasibility_cube.py", "scripts/audit_dense_feasibility_cube.py",
         ".github/workflows/dense-feasibility-cube.yml")
SPECS = (("row_diagonal", (2, 3, 4, 5, 6, 7)), ("spd", (2, 3, 4, 5, 6, 7)), ("spd", (3, 5, 7)))
N = 128


def encoded(value):
    if isinstance(value, Fraction):
        return [value.numerator, value.denominator]
    if isinstance(value, dict):
        return {key: encoded(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [encoded(item) for item in value]
    return value


def save(path, value):
    path.write_text(json.dumps(encoded(value), sort_keys=True, separators=(",", ":")) + "\n")


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def word32(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def word16(value):
    word = word32(value)
    assert word & 65535 == 0
    return word >> 16


def histogram(values):
    return [[value, count] for value, count in sorted(Counter(values).items())]


def squared_norm(values):
    return sum((Fraction.from_float(value) ** 2 for value in values), Fraction(0))


def matvec(matrix, source):
    forward, reverse = [], []
    # Deliberately use every coefficient: no rank-one/diagonal matvec shortcut.
    for row in matrix:
        products = [f32(weight * value) for weight, value in zip(row, source, strict=True)]
        total = 0.0
        for value in products:
            total = f32(total + value)
        forward.append(total)
        total = 0.0
        for value in reversed(products):
            total = f32(total + value)
        reverse.append(total)
    return dict(forward32=[word32(value) for value in forward], reverse32=[word32(value) for value in reverse]), forward


def quantize(value, precision, rule):
    multiplier = 2 ** (precision - 1)
    index = round(value * multiplier) if rule == "rne" else int(value * multiplier)
    return index / multiplier


def configuration(identifier, kind, precisions):
    length, amplitude = len(precisions), 1 / 128
    vector = []
    for precision in precisions:
        half = 2 ** (precision - 8)
        vector.extend((half, half, -half, -half))
    padding = amplitude if kind == "row_diagonal" else 2 * amplitude
    count = (N - len(vector)) // 2
    vector.extend([padding] * count + [-padding] * count)
    if kind == "row_diagonal":
        matrix = [[vector[j] + (abs(vector[i]) / 128 if i == j else 0.0) for j in range(N)] for i in range(N)]
        eigenvalues = None
        budget = Fraction(N, 2 * 128 ** 2)
    else:
        matrix = [[64 * vector[i] * vector[j] + (1.0 if i == j else 0.0) for j in range(N)] for i in range(N)]
        eigenvalues = dict(minimum=Fraction(1), maximum=1 + 64 * squared_norm(vector))
        budget = Fraction(1, 4)
    cases = []
    for mask in range(1 << length):
        labels = [(mask >> j) & 1 for j in range(length)] + [0]
        source = []
        for j, precision in enumerate(precisions):
            difference = labels[j + 1] - labels[j]
            pulse = (0, 1) if difference > 0 else (2, 3) if difference < 0 else (0, 2)
            block = [1.0] * 4
            for position in pulse:
                block[position] += 2 ** -precision
            source.extend(block)
        source.extend([1.0] * (N - len(source)))
        h = [int(source[4 * j] == source[4 * j + 1]) for j in range(length)]
        parity, relative = 0, []
        for j, bit in enumerate(h):
            if j:
                relative.append(parity)
            parity ^= bit
        retained = sum(bit << j for j, bit in enumerate(relative)) | (parity << (length - 1))
        early = []
        for j in range(length):
            bit = 0
            for item in h[j:]:
                bit ^= item
            early.append(bit)
        reference, target = matvec(matrix, source)
        reference_norm = squared_norm(target)
        profiles = []
        for rule in ("rne", "trunc"):
            for precision in (*precisions, 8):
                reconstruction = [quantize(value, precision, rule) for value in source]
                outputs, values = matvec(matrix, reconstruction)
                residual = [Fraction.from_float(value) - Fraction.from_float(original)
                            for value, original in zip(reconstruction, source, strict=True)]
                output_error = [Fraction.from_float(value) - Fraction.from_float(original)
                                for value, original in zip(values, target, strict=True)]
                receiving_sse = sum(value * value for value in output_error)
                profiles.append(dict(rule=rule, precision=precision, quantized16=[word16(value) for value in reconstruction],
                                     outputs=outputs, source_error_histogram=histogram(residual), source_sse=sum(value * value for value in residual),
                                     receiving_sse=receiving_sse, accept_absolute=receiving_sse <= budget,
                                     accept_relative=576 * receiving_sse <= reference_norm if kind == "spd" else None))
        cases.append(dict(id=mask, source16=[word16(value) for value in source], source_histogram=histogram([word16(value) for value in source]),
                          source_norm=squared_norm(source), reference=reference, reference_norm=reference_norm,
                          h=h, retained=retained, early=early, profiles=profiles))
    return dict(id=identifier, family=kind, precisions=precisions, N=N, K=N, vector16=[word16(value) for value in vector],
                matrix16=[[word16(value) for value in row] for row in matrix], rank_claim=N,
                eigenvalues=eigenvalues, absolute_budget=budget, cases=cases)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "provenance.json", dict(schema="dense-feasibility-cube-v1", protocol_sha256=args.protocol_sha256,
                                              source_hashes={path: sha256(Path(path).read_bytes()).hexdigest() for path in PATHS},
                                              arithmetic="full dense binary32 separate products and forward/reverse additions",
                                              scope="Finite dense/SPD construction; no trained-network, native low-bit mode, device speed, energy or novelty claim"))
    totals = dict(configurations=0, patterns=0, profiles=0, matrix_entries=0)
    try:
        with (args.output / "configurations.jsonl").open("w") as stream:
            for identifier, (kind, precisions) in enumerate(SPECS):
                value = configuration(identifier, kind, precisions)
                stream.write(json.dumps(encoded(value), separators=(",", ":")) + "\n")
                totals["configurations"] += 1
                totals["patterns"] += len(value["cases"])
                totals["profiles"] += sum(len(case["profiles"]) for case in value["cases"])
                totals["matrix_entries"] += N * N
        save(args.output / "producer.json", dict(status="recorded", **totals))
        print(json.dumps(dict(status="recorded", **totals)))
    except Exception:
        save(args.output / "producer-failure.json", dict(status="failed", **totals, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
