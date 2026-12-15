"""Exact finite source-law discriminator; no network or device benchmark."""

import argparse
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from math import comb
from pathlib import Path
import resource
import struct
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/nonlinear-statistical-closure-20261215/protocol.json"
PROTOCOL_SHA = "a3202a4d751946e3951283f316e75d48a00cf58aa3998ec1b4f8b485b71eea3d"
SOURCES = (
    "scripts/probe_nonlinear_statistical_closure.py",
    "scripts/audit_nonlinear_statistical_closure.py",
    "scripts/check_nonlinear_statistical_closure.py",
    ".github/workflows/nonlinear-statistical-closure.yml",
    "scripts/research_log_capsule.py",
    "data/nonlinear-statistical-closure-20261215/protocol.json",
)


def binary32_word(value):
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def e4_value(code):
    sign = -1 if code & 128 else 1
    exponent, fraction = (code & 127) >> 3, code & 7
    if exponent == 15 and fraction == 7:
        raise ValueError("NaN E4 code")
    magnitude = F(fraction, 512) if not exponent else F(8 + fraction) * F(2) ** (exponent - 10)
    return sign * magnitude


E4_CODES = tuple(code for code in range(256) if code & 127 != 127)


@lru_cache(maxsize=8)
def scalar(value):
    word = binary32_word(value)
    assert word & 65535 == 0
    normalized = value * 32
    code = min(E4_CODES, key=lambda c: (abs(e4_value(c) - normalized), c & 1, c))
    decoded = e4_value(code) / 32
    return {
        "source": str(value), "bf16": word >> 16,
        "normalized": str(normalized), "normalized_fp32": binary32_word(normalized),
        "e4": code, "decoded": str(decoded), "error": str(decoded - value),
    }


def sign_vectors(width):
    if width in (2, 4):
        return list(product((-1, 1), repeat=width))
    return [(1,) * width, tuple(1 if i % 2 == 0 else -1 for i in range(width))]


def matrix_strings(matrix):
    return [[str(x) for x in row] for row in matrix]


def finite_family(width, signs, family_id, stream, first_record):
    mixing = F(width - 1, 16384)
    population = comb(width, width // 2)
    mean = [F(0) for _ in range(width)]
    source_second = [[F(0) for _ in range(width)] for _ in range(width)]
    error_second = [[F(0) for _ in range(width)] for _ in range(width)]
    marginals = [{} for _ in range(width)]
    total, ones_loss, matched_loss, count = F(0), F(0), F(0), 0
    for hidden in product((-1, 1), repeat=width):
        weight = (1 - mixing) / 2**width
        if sum(hidden) == 0:
            weight += mixing / population
        for coin in (-1, 1):
            probability = weight / 2
            source = [F(v) * (8 * t - F(coin, 16)) for v, t in zip(signs, hidden)]
            entries = [scalar(x) for x in source]
            errors = [F(entry["error"]) for entry in entries]
            maximum = max(abs(x) for x in source)
            exponent = -20
            while 448 * F(2) ** exponent < maximum:
                exponent += 1
            record = {
                "family": family_id, "T": list(hidden), "Z": coin,
                "probability": str(probability), "scale_exponent": exponent,
                "source_bf16": [e["bf16"] for e in entries],
                "normalized_fp32": [e["normalized_fp32"] for e in entries],
                "e4_codes": [e["e4"] for e in entries],
                "errors": [str(e) for e in errors],
            }
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            count += 1
            total += probability
            ones_loss += probability * sum(errors) ** 2
            matched_loss += probability * sum(v * e for v, e in zip(signs, errors)) ** 2
            for i, x in enumerate(source):
                mean[i] += probability * x
                key = str(x)
                marginals[i][key] = str(F(marginals[i].get(key, "0")) + probability)
                for j, y in enumerate(source):
                    source_second[i][j] += probability * x * y
                    error_second[i][j] += probability * errors[i] * errors[j]
    return {
        "id": family_id, "width": width, "signs": list(signs),
        "mixing": str(mixing), "first_record": first_record, "records": count,
        "mass": str(total), "mean": [str(x) for x in mean],
        "source_second": matrix_strings(source_second),
        "error_second": matrix_strings(error_second), "marginals": marginals,
        "ones_loss": str(ones_loss), "matched_loss": str(matched_loss),
    }


def large_family(width, signs):
    half = width // 2
    pair_counts = [comb(width - 2, half - 2), comb(width - 2, half - 1),
                   comb(width - 2, half - 1), comb(width - 2, half)]
    return {
        "width": width, "signs": list(signs),
        "population": comb(width, half), "one_positive": comb(width - 1, half - 1),
        "pair_counts_pp_pm_mp_mm": pair_counts, "mixing": str(F(width - 1, 16384)),
        "T_off_diagonal": str(F(-1, 16384)),
        "source_diagonal": str(F(16385, 256)), "source_off_diagonal_per_sign": "0",
        "error_diagonal": "1/256", "error_off_diagonal_per_sign": "1/256",
        "ones_loss": str(F(sum(signs) ** 2, 256)),
        "matched_loss": str(F(width**2, 256)),
        "independent_source_ones_loss": str(F(width, 256)),
        "independent_source_matched_loss": str(F(width, 256)),
        "scope": "Exact binomial moments, not full support enumeration",
    }


def multiply(left, right):
    return [[sum((x * y for x, y in zip(row, column)), F(0))
             for column in zip(*right)] for row in left]


def transpose(matrix):
    return list(map(list, zip(*matrix)))


def inverse2(matrix):
    (a, b), (c, d) = matrix
    determinant = a * d - b * c
    return [[d / determinant, -b / determinant], [-c / determinant, a / determinant]]


def cross_moment(left, right):
    return [[sum((x[i] * y[j] for x, y in zip(left, right)), F(0)) / len(left)
             for j in range(len(right[0]))] for i in range(len(left[0]))]


def decoder_control():
    source = [[F(x) for x in row] for row in ((-2, 1), (-1, -2), (1, 2), (2, -1))]
    quantized = [[F(3, 2) if x > 0 else F(-3, 2) for x in row] for row in source]
    cy, cq = cross_moment(source, source), cross_moment(quantized, quantized)
    cqy = cross_moment(quantized, source)
    gain = multiply(cqy, inverse2(cy))
    decoder = multiply(transpose(cqy), inverse2(cq))
    recovered = transpose(multiply(decoder, transpose(quantized)))
    losses = [sum((x - q) ** 2 for x, q in zip(row, out))
              for row, out in zip(source, quantized)]
    partitions = []
    values = list(map(F, (-2, -1, 1, 2)))
    for split in (1, 2, 3):
        cells = (values[:split], values[split:])
        centers = [sum(cell) / len(cell) for cell in cells]
        loss = sum(sum((x - center) ** 2 for x in cell)
                   for cell, center in zip(cells, centers)) / 4
        partitions.append({"split": split, "centers": [str(x) for x in centers], "mse": str(loss)})
    return {
        "source": matrix_strings(source), "quantized": matrix_strings(quantized),
        "source_second": matrix_strings(cy), "quantized_second": matrix_strings(cq),
        "cross_quantized_source": matrix_strings(cqy), "gain": matrix_strings(gain),
        "decoder": matrix_strings(decoder), "recovered": matrix_strings(recovered),
        "identity_mse": str(sum(losses) / 4),
        "decoded_mse": str(sum(sum((x - y) ** 2 for x, y in zip(row, out))
                               for row, out in zip(source, recovered)) / 4),
        "scalar_partitions": partitions,
    }


def stochastic_control():
    probabilities = (F(7, 8), F(1, 16))
    gaps = (F(1, 2), F(1))
    scalars = [{"probability": str(p), "count": int(65536 * p), "gap": str(gap),
                "variance": str(gap**2 * p * (1 - p))}
               for p, gap in zip(probabilities, gaps)]
    pairs = []
    for left, right in product(scalars, repeat=2):
        n, m = left["count"], right["count"]
        joint = 0
        for word in range(65536):
            reverse = 0
            remaining = word
            for _ in range(16):
                reverse = (reverse << 1) | (remaining & 1)
                remaining >>= 1
            joint += word >= 65536 - n and reverse >= 65536 - m
        pairs.append({"counts": [n, m], "joint_successes": joint,
                      "covariance": str(F(joint, 65536) - F(n * m, 65536**2))})
    return {"scalars": scalars, "pairs": pairs,
            "average_variance": str(sum(F(s["variance"]) for s in scalars) / 2),
            "scope": "Stipulated finite threshold law; not native GPU conformance"}


def independent_control():
    values = [F(x, 16) for x in (-129, -127, 127, 129)]
    errors = [F(scalar(x)["error"]) for x in values]
    return {"source_mean": str(sum(values) / 4), "source_second": str(sum(x*x for x in values) / 4),
            "error_mean": str(sum(errors) / 4), "error_second": str(sum(x*x for x in errors) / 4),
            "cross_coordinate_moments": "0 by declared product law"}


def execute(output, expected_protocol):
    started = time.monotonic()
    if expected_protocol != PROTOCOL_SHA or sha256(PROTOCOL.read_bytes()).hexdigest() != PROTOCOL_SHA:
        raise ValueError("frozen protocol identity")
    output.mkdir(parents=True, exist_ok=False)
    families, first = [], 0
    with (output / "cases.jsonl").open("w") as stream:
        for width in (2, 4, 8):
            for number, signs in enumerate(sign_vectors(width)):
                family = finite_family(width, signs, f"k{width}-v{number}", stream, first)
                first += family["records"]
                families.append(family)
    results = {
        "native": [scalar(F(x, 16)) for x in (-129, -127, 127, 129)],
        "finite": families,
        "large": [large_family(k, signs) for k in (128, 256) for signs in sign_vectors(k)],
        "decoder": decoder_control(), "stochastic": stochastic_control(),
        "independent": independent_control(), "total_records": first,
    }
    report = {
        "schema": 1, "protocol_sha256": PROTOCOL_SHA,
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
        "source_sha256": {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCES},
        "results": results, "wall_seconds": time.monotonic() - started,
        "peak_rss_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "scope": "Exact finite source-law and format reference; no neural, native accumulator, energy or novelty claim",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("revision", "wall_seconds", "peak_rss_KiB")}))
    print(json.dumps({"families": len(families), "records": first, "large_cases": 4}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    execute(args.output, args.protocol_sha256)


if __name__ == "__main__":
    main()
