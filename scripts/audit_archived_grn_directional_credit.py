"""Rebuild each frame certificate from the realized projection rows."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import combinations
import json
from math import ceil, isqrt
from pathlib import Path

from archived_grn_fc2_credit import PROTOCOL as PARENT, load, operands, quantize
from archived_grn_directional_credit import PROTOCOL, SPECTRAL, archive
from archived_grn_spectral_credit import EVIDENCE


def scalar(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def diagonal_intervals(rows):
    lower, upper = [], []
    for i, vector in enumerate(rows):
        mass = sum(abs(scalar(vector, other)) for j, other in enumerate(rows) if i != j)
        diagonal = scalar(vector, vector)
        lower.append(diagonal - mass)
        upper.append(diagonal + mass)
    return lower, upper


def check_descriptors(weights, descriptor, bits):
    frame = descriptor["frame"]
    n = len(weights)
    assert len(frame) == n and all(len(row) == n for row in frame)
    assert max(abs(value) for row in frame for value in row) <= 1 << bits
    columns = list(zip(*frame, strict=True))
    lower, upper = diagonal_intervals(columns)
    assert descriptor["frame_lower"] == min(lower) > 0
    assert descriptor["frame_upper"] == max(upper)
    coefficient_columns = list(zip(*(row[:256] for row in weights), strict=True))
    raw_vectors = [[scalar(column, coefficients) for coefficients in coefficient_columns] for column in columns]
    small, large = diagonal_intervals(raw_vectors)
    order = sorted(range(n), key=lambda index: (-max(1, large[index]), index))
    assert order == descriptor["order"]
    assert descriptor["major"] == [max(1, large[i]) for i in order]
    assert descriptor["minor"] == sorted((max(0, value) for value in small), reverse=True)
    return [raw_vectors[i] for i in order]


def rounded_radius(x):
    # ceil(sqrt(x)) without a post-rounding comparison.
    return 0 if not x else isqrt(x - 1) + 1


def check_curve(source, row, vectors, prepared, old, baseline, ranks, bits):
    residual = [q - x for q, x in zip(quantize(source)[:256], source[:256], strict=True)]
    energy = scalar(residual, residual)
    assert energy == row["energy"] == baseline["residual_energy"]
    h, bounded = [], []
    cap = (1 << (bits - 1)) - 1
    for vector in vectors:
        h.append(scalar(vector, residual) ** 2)
        peak, step = max(map(abs, vector)), 1
        while step * cap < peak:
            step *= 2
        encoded = [step * round(Fraction(value, step)) for value in vector]
        radius = sum((x - q) ** 2 for x, q in zip(vector, encoded, strict=True))
        bound_h = abs(scalar(encoded, residual)) + rounded_radius(energy) * rounded_radius(radius)
        bounded.append(bound_h**2)

    for label, squares in (("exact_frame", h), ("int16_frame", bounded)):
        major = prepared["major"]
        smallest = None
        for count in range(len(vectors) + 1):
            tail = major[count] if count < len(major) else 0
            terms = (Fraction(value * (major[i] - tail), major[i]) for i, value in enumerate(squares[:count]))
            upper = ceil((tail * energy + sum(terms, Fraction(0))) / prepared["frame_lower"])
            smallest = upper if smallest is None else min(smallest, upper)
            if count in ranks:
                assert row[label][str(count)] == smallest >= old["exact"][1]
    for rank in ranks:
        tail_min = prepared["minor"][rank] if rank < len(vectors) else 0
        minimum = tail_min * energy // prepared["frame_upper"]
        assert row["ideal_floor"][str(rank)] == max(old["exact"][1], minimum)


def check_tables(rows, exact, baseline, parent, ranks):
    checked = Counter()
    start = 0
    for cohort in parent["spatial_cohorts"]:
        end = start + len(cohort)
        reference = {"exact": sum(row["reference"] for row in exact[start:end]),
                     "coordinate1": sum(row["lower_reference"]["1"] for row in baseline[start:end])}
        for label, scale in reference.items():
            for certificate in ("exact_frame", "int16_frame", "ideal_floor"):
                for rank in ranks:
                    candidates = [row[certificate][str(rank)] for row in rows[start:end]]
                    for k in parent["tolerance_divisors"]:
                        allowed = max(size for size in range(len(cohort) + 1)
                                      if any(sum(subset) * k**2 <= scale for subset in combinations(candidates, size)))
                        checked[f"{label}/{certificate}/{rank}/{k}"] += allowed
        start = end
    assert start == len(rows)
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    directory = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    parent = json.loads(PARENT.read_bytes())
    positions = [position for cohort in parent["spatial_cohorts"] for position in cohort]
    old, scalar_baseline = archive(EVIDENCE), archive(SPECTRAL)
    candidate = json.loads(gzip.decompress((directory / "summary.json.gz").read_bytes()))
    assert candidate["protocol_sha256"] == sha256(raw).hexdigest()
    assert candidate["spectral_sha256"] == sha256(SPECTRAL.read_bytes()).hexdigest()
    ranks = protocol["query_counts"]
    totals = Counter()
    rows = 0
    for block, layer, exact, baseline in zip(parent["blocks"], candidate["layers"], old["layers"],
                                              scalar_baseline["layers"], strict=True):
        assert block == layer["block"] == exact["block"] == baseline["block"]
        weights, inputs, _ = operands(load(block, positions))
        vectors = check_descriptors(weights, layer["descriptor"], protocol["frame_bits"])
        for source, row, state, scalar_state in zip(inputs, layer["rows"], exact["rows"], baseline["rows"], strict=True):
            check_curve(source, row, vectors, layer["descriptor"], state, scalar_state, ranks, protocol["projection_bits"])
            rows += 1
        totals.update(check_tables(layer["rows"], exact["rows"], baseline["rows"], parent, ranks))
    assert totals == candidate["totals"]
    counts = {"frames": len(candidate["layers"]), "rows": rows, "aggregate_choices": len(totals),
              "cohort_choices": len(totals) * len(candidate["layers"]) * len(parent["spatial_cohorts"])}
    (directory / "audit.json").write_text(json.dumps({"counts": counts, "totals": totals}, indent=2, sort_keys=True) + "\n")
    print(json.dumps(counts, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
