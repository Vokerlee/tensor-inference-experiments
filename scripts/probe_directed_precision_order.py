"""Record exhaustive finite floor-precision contrasts and a dense BF16 fixture."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import struct
import traceback


PATHS = ("scripts/probe_directed_precision_order.py", "scripts/audit_directed_precision_order.py",
         ".github/workflows/directed-precision-order.yml")
BASES2 = (((0, 0), (0, 0)), ((1, 0), (0, 1)), ((1, 1), (1, -1)),
          ((1, 1), (0, 1)), ((1, -1), (0, 0)), ((1, -2), (0, 0)),
          ((1, 0), (0, 2)), ((1, -1), (0, 1)))
BASES3 = (((1, 0, 0), (0, 1, 0), (0, 0, 1)),
          ((1, -1, 0), (0, 1, -1), (0, 0, 1)),
          ((1, -1, 1), (0, 1, 1), (0, 0, 1)),
          ((1, -1, 0), (0, 1, -1), (1, 0, 1)))


def save(path, value):
    path.write_text(json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n")


def gram(matrix):
    width = len(matrix[0])
    return [[sum(row[i] * row[j] for row in matrix) for j in range(width)] for i in range(width)]


def floor_units(source, b, precision):
    shift = b - precision
    return [(value >> shift) << shift for value in source]


def loss(matrix, source, b, precision):
    reconstruction = floor_units(source, b, precision)
    return sum(sum(weight * (value - original) for weight, value, original in zip(row, reconstruction, source, strict=True)) ** 2
               for row in matrix)


def small_specs():
    for b in range(3, 8):
        for p in range(3, b):
            a = 2 ** (b - p)
            boundary = [((2 * (a - 1) + offset, -a), (0, 2 * (a - 1))) for offset in (-1, 0, 1)]
            for q in range(2, p):
                for index, matrix in enumerate((*BASES2, *boundary)):
                    yield dict(b=b, p=p, q=q, family="positive2", base=index, signs=0, matrix=matrix)
    for b in range(3, 6):
        for p in range(3, b):
            for q in range(2, p):
                for index, base in enumerate(BASES3):
                    for mask in range(8):
                        matrix = [[value * (-1 if mask & (1 << j) else 1) for j, value in enumerate(row)] for row in base]
                        yield dict(b=b, p=p, q=q, family="signed3", base=index, signs=mask, matrix=matrix)


def small_record(identifier, spec):
    b, p, q, matrix = (spec[key] for key in ("b", "p", "q", "matrix"))
    width, base, a = len(matrix[0]), 2 ** (b - 1), 2 ** (b - p)
    g = gram(matrix)
    negative = [sum(-value for j, value in enumerate(row) if j != i and value < 0) for i, row in enumerate(g)]
    margins = [a * g[i][i] - 2 * (a - 1) * negative[i] for i in range(width)]
    contrasts = [loss(matrix, source, b, q) - loss(matrix, source, b, p)
                 for source in product(range(base, 2 * base), repeat=width)]
    attainers = []
    for i, margin in enumerate(margins):
        if margin < 0:
            source = [base + (a if j == i else a - 1 if g[i][j] < 0 else 0) for j in range(width)]
            attainers.append(dict(row=i, source_units=source,
                                  coarser=[dict(q=coarse, contrast=loss(matrix, source, b, coarse) - loss(matrix, source, b, p))
                                           for coarse in range(2, p)]))
    return dict(id=identifier, **spec, K=width, gram=g, negative_sums=negative, margins=margins,
                criterion=all(value >= 0 for value in margins), contrasts=contrasts,
                minimum=min(contrasts), counterexample_index=next((i for i, value in enumerate(contrasts) if value < 0), None),
                attainers=attainers)


def pair_records():
    for b in range(3, 9):
        for p in range(3, b):
            a = 2 ** (b - p)
            for q in range(2, p):
                limit = 2 ** (p - q)
                gaps = []
                for u, z, t, s in product(range(a), range(a), range(limit), range(limit)):
                    v, w = u + a * t, z + a * s
                    diagonal = v * v + w * w - u * u - z * z
                    cross = v * w - u * z
                    gaps.append(2 * (a - 1) * diagonal - 2 * a * cross)
                yield dict(b=b, p=p, q=q, A=a, shifts=limit, gaps=gaps)


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def word32(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def word16(value):
    word = word32(value)
    assert word & 65535 == 0
    return word >> 16


def dense_product(matrix, source):
    forward, reverse = [], []
    for row in matrix:
        products = [f32(weight * value) for weight, value in zip(row, source, strict=True)]
        first = second = 0.0
        for value in products:
            first = f32(first + value)
        for value in reversed(products):
            second = f32(second + value)
        forward.append(first)
        reverse.append(second)
    return dict(forward32=[word32(value) for value in forward], reverse32=[word32(value) for value in reverse]), forward


def squared_units(values, reference, bits):
    total = sum((Fraction.from_float(value) - Fraction.from_float(original)) ** 2
                for value, original in zip(values, reference, strict=True)) * 2 ** (2 * bits)
    assert total.denominator == 1
    return total.numerator


def near_isometry():
    n = 128
    units = [[65536 if i == j else -256 if i == 0 or j == 0 else 1 for j in range(n)] for i in range(n)]
    matrix = [[value / 65536 for value in row] for row in units]
    g = gram(units)
    negative = [sum(-value for j, value in enumerate(row) if j != i and value < 0) for i, row in enumerate(g)]
    decisions = [dict(p=p, margins=[2 ** (8 - p) * g[i][i] - 2 * (2 ** (8 - p) - 1) * negative[i] for i in range(n)])
                 for p in range(3, 8)]
    cases = []
    for p in range(3, 7):
        a = 2 ** (8 - p)
        source_units = [128 + a] + [128 + a - 1] * (n - 1)
        source = [value / 128 for value in source_units]
        reference, target = dense_product(matrix, source)
        profiles = []
        for precision in range(2, p + 1):
            quantized_units = floor_units(source_units, 8, precision)
            reconstruction = [value / 128 for value in quantized_units]
            outputs, values = dense_product(matrix, reconstruction)
            profiles.append(dict(precision=precision, quantized16=[word16(value) for value in reconstruction], outputs=outputs,
                                 source_sse_units=squared_units(reconstruction, source, 7),
                                 receiving_sse_units=squared_units(values, target, 23),
                                 absolute_product_units=[sum(abs(weight * value) for weight, value in zip(row, quantized_units, strict=True)) for row in units]))
        cases.append(dict(p=p, source16=[word16(value) for value in source], reference=reference,
                          reference_norm_units=squared_units(target, [0.0] * n, 23),
                          reference_absolute_product_units=[sum(abs(weight * value) for weight, value in zip(row, source_units, strict=True)) for row in units],
                          profiles=profiles))
    return dict(N=n, K=n, matrix16=[[word16(value) for value in row] for row in matrix],
                weight_unit_bits=16, source_unit_bits=7, product_unit_bits=23,
                perturbation_upper=[1599, 32768], condition_upper=[21, 19],
                source_sse_unit_bits=14, receiving_sse_unit_bits=46,
                universal_floor_margins=decisions, cases=cases)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "provenance.json", dict(schema="directed-precision-order-v1", protocol_sha256=args.protocol_sha256,
                                              source_hashes={path: sha256(Path(path).read_bytes()).hexdigest() for path in PATHS},
                                              scope="Finite exact floor-order criterion; not mechanized proof, trained neural frequency, native mode or energy claim"))
    totals = dict(small_rows=0, contrasts=0, pair_rows=0, pair_cases=0, near_cases=0, near_profiles=0)
    try:
        with (args.output / "small.jsonl").open("w") as stream:
            for identifier, spec in enumerate(small_specs()):
                record = small_record(identifier, spec)
                stream.write(json.dumps(record, separators=(",", ":")) + "\n")
                totals["small_rows"] += 1
                totals["contrasts"] += len(record["contrasts"])
        with (args.output / "pairs.jsonl").open("w") as stream:
            for record in pair_records():
                stream.write(json.dumps(record, separators=(",", ":")) + "\n")
                totals["pair_rows"] += 1
                totals["pair_cases"] += len(record["gaps"])
        near = near_isometry()
        save(args.output / "near-isometry.json", near)
        totals["near_cases"] = len(near["cases"])
        totals["near_profiles"] = sum(len(case["profiles"]) for case in near["cases"])
        save(args.output / "producer.json", dict(status="recorded", **totals))
        print(json.dumps(dict(status="recorded", **totals)))
    except Exception:
        save(args.output / "producer-failure.json", dict(status="failed", **totals, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
