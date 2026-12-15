"""Replay receiver certificates on fixed archived operands without loading a model."""

import argparse
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
import json
from math import isqrt
from pathlib import Path

from normalization_scale_certificates import reciprocal_median
from partial_gram_contrast import binary, decoded, integer_units
from probe_partial_gram_contrast import inputs


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/captured-scale-receiver-frontier-20261216/protocol.json"
GRID = 2**24
EPS = F(1, 2**16)
LEVELS = {"symmetric-int4": tuple(range(0, 15, 2)), "e2m1": (0, 1, 2, 3, 4, 6, 8, 12)}


def root_bound(value, upward):
    n = isqrt(value.numerator * GRID**2 // value.denominator)
    return F(n + int(upward and F(n, GRID)**2 < value), GRID)


def ceil_power2(value):
    shift = value.numerator.bit_length() - value.denominator.bit_length()
    step = binary(shift)
    return step * 2 if step < value else step


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def matvec(weight, vector):
    return tuple(dot(row, vector) for row in weight)


def encode(source, name, mode):
    levels = LEVELS[name]
    maximum = max(map(abs, source))
    ideal = 2 * maximum / levels[-1] if maximum else F(1)
    stored = ceil_power2(ideal)
    scale = stored if mode == "header-first" else ideal
    payload = []
    for value in source:
        index = min(range(len(levels)), key=lambda j: (abs(2 * abs(value) - scale * levels[j]), j % 2))
        payload.append(levels[index] if value >= 0 else -levels[index])
    return ideal, stored, payload


def group_records(weight, weight_unit, values, group_size, name, mode):
    records, partials = [], []
    for start in range(0, len(values), group_size):
        end = start + group_size
        source = values[start:end]
        rows = [row[start:end] for row in weight]
        ideal, stored, payload = encode(source, name, mode)
        outputs = tuple(value * weight_unit * stored / 2 for value in matvec(rows, payload))
        weights2 = sum(dot(row, row) for row in rows) * weight_unit**2
        residual2 = sum((x - ideal * code / 2)**2 for x, code in zip(source, payload, strict=True))
        records.append({"a": ideal / stored, "w2": dot(outputs, outputs), "source_residual2": residual2,
                        "weight_frobenius2": weights2})
        partials.append(outputs)
    return records, partials


def choose(entries, cap):
    positive = {point: mass for point, mass in entries.items() if mass}
    return min(reciprocal_median(positive), cap) if positive else cap


def score(profile, beta):
    return sum(mass * abs(beta - point) for point, mass in profile.items())


def bucket_upper(profile):
    result = defaultdict(F)
    result[F(0)] = profile.get(F(0), F(0))
    for trial, mass in profile.items():
        if trial == 0:
            continue
        index = min(3, int(4 * (trial - 1)))
        left = F(4 + index, 4)
        right = left + F(1, 4)
        right_mass = mass * (trial - left) * 4
        result[left] += mass - right_mass
        result[right] += right_mass
    return result


def certificates(groups, residual, decoded2, cosine):
    rho2 = 1 - cosine * cosine
    cap = cosine * root_bound(decoded2, False) / EPS
    ratios = [group["a"] for group in groups]
    weights = [group["w"] for group in groups]
    norm_sum = sum(weights)
    profile = defaultdict(F)
    profile[F(0)] = residual
    for ratio, weight in zip(ratios, weights, strict=True):
        profile[1 / ratio] += ratio * weight
    bucket = bucket_upper(profile)
    lo, hi = min(ratios), max(ratios)
    range_beta = min(2 / (lo + hi), cap) if residual < norm_sum * lo else F(0)
    uncertainty = max(abs(range_beta * lo - 1), abs(range_beta * hi - 1))
    choices = {
        "unit": (F(1), score(profile, F(1))),
        "fixed": (F(4, 3), score(profile, F(4, 3))),
        "range": (range_beta, uncertainty * norm_sum + residual * range_beta),
        "buckets": (choose(bucket, cap), None),
        "full-profile": (choose(profile, cap), None),
    }
    result = {}
    for name, (beta, bound) in choices.items():
        if bound is None:
            bound = score(bucket if name == "buckets" else profile, beta)
        result[name] = {"beta": str(beta), "bound": str(bound),
                        "accept": 0 < beta <= cap and bound * bound <= rho2 * decoded2}
    return result


def scalar_strings(record):
    return {name: str(value) for name, value in record.items()}


def evaluate(values, weight, weight_unit, raw, size, name, mode, cosines):
    groups, partials = group_records(weight, weight_unit, values, size, name, mode)
    for group in groups:
        group["w"] = root_bound(group["w2"], True)
    residual = min(sum(root_bound(group["weight_frobenius2"] * group["source_residual2"], True)
                       for group in groups),
                   root_bound(sum(group["weight_frobenius2"] for group in groups)
                              * sum(group["source_residual2"] for group in groups), True))
    implemented = tuple(map(sum, zip(*partials)))
    decoded2 = dot(implemented, implemented)
    decisions = {contract: [certificates(groups, radius, decoded2, cosine) for cosine in cosines]
                 for contract, radius in (("headers", F(0)), ("full", residual))}
    header = tuple(sum(group["a"] * partial[index] for group, partial in zip(groups, partials, strict=True))
                   for index in range(len(implemented)))
    checks = {}
    for contract, reference in (("headers", header), ("full", raw)):
        norm2, inner = dot(reference, reference), dot(reference, implemented)
        if min(decoded2, norm2) <= EPS**2:
            raise ValueError("a frozen angular label crossed the clamp")
        checks[contract] = {"reference2": str(norm2), "inner": str(inner),
                            "accept": [inner >= 0 and inner**2 >= cosine**2 * norm2 * decoded2 for cosine in cosines]}
    return {"group_size": size, "format": name, "mode": mode, "decoded2": str(decoded2),
            "payload_radius": str(residual), "groups": [scalar_strings(group) for group in groups],
            "decisions": decisions, "labels": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text())
    cosines = tuple(map(F, protocol["tolerance_cosines"]))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "cases.jsonl").open("x") as output:
        for layer, matrix, sources, indices in inputs(ROOT):
            ints, we = integer_units(decoded(word) for row in matrix for word in row)
            width = len(sources[0])
            weight = tuple(ints[j:j + width] for j in range(0, len(ints), width))
            for words, spatial in zip(sources, indices, strict=True):
                values = tuple(map(decoded, words))
                raw = tuple(result * binary(we) for result in matvec(weight, values))
                for size, name, mode in product(protocol["group_sizes"], protocol["formats"], protocol["encoder_modes"]):
                    case = evaluate(values, weight, binary(we), raw, size, name, mode, cosines)
                    case.update(layer=layer, spatial_index=spatial)
                    output.write(json.dumps(case, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
