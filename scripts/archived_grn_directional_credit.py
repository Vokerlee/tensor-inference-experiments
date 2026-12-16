"""Certify directional residual observations with a rounded prepared frame."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from math import ceil, isqrt
from pathlib import Path
from zipfile import ZipFile

from archived_grn_fc2_credit import PROTOCOL as PARENT, ROOT, load, operands, quantize
from archived_grn_spectral_credit import EVIDENCE, dot
from whole_receiver_bounds import gram, limits, multiply
from whole_receiver_proposals import jacobi


PROTOCOL = ROOT / "data/archived-grn-directional-credit-20261216/protocol.json"
SPECTRAL = ROOT / "reports/statistics/2026-12-16-archived-grn-spectral-credit/evidence.zip"


def archive(path):
    with ZipFile(path) as evidence:
        return json.loads(gzip.decompress(evidence.read("summary.json.gz")))


def transpose(matrix):
    return list(zip(*matrix, strict=True))


def radii(matrix):
    return [sum(abs(x) for j, x in enumerate(row) if i != j) for i, row in enumerate(matrix)]


def prepare(weights, frame_bits):
    panel = [row[:256] for row in weights]
    g = gram(transpose(panel))
    proposed, _ = jacobi(g)
    frame = [[round(value * (1 << frame_bits)) for value in row] for row in proposed]
    lower, upper = limits(gram(frame))
    assert lower > 0
    projected = multiply(transpose(frame), multiply(g, frame))
    spread = radii(projected)
    major = [max(1, row[i] + spread[i]) for i, row in enumerate(projected)]
    minor = [max(0, row[i] - spread[i]) for i, row in enumerate(projected)]
    order = sorted(range(len(frame)), key=lambda index: (-major[index], index))
    descriptor = {"frame": frame, "frame_lower": lower, "frame_upper": upper,
                  "major": [major[i] for i in order], "minor": sorted(minor, reverse=True), "order": order}
    columns = transpose(frame)
    vectors = multiply([columns[i] for i in order], panel)
    return descriptor, vectors


def encode_vectors(vectors, bits):
    maximum_code = (1 << (bits - 1)) - 1
    encoded = []
    for vector in vectors:
        required = (max(map(abs, vector)) + maximum_code - 1) // maximum_code
        step = 1 << (required - 1).bit_length() if required else 1
        codes = [round(Fraction(value, step)) for value in vector]
        assert max(map(abs, codes)) <= maximum_code
        radius_squared = sum((x - c * step) ** 2 for x, c in zip(vector, codes, strict=True))
        encoded.append((step, codes, radius_squared))
    return encoded


def root_up(value):
    lower = isqrt(value)
    return lower + (lower * lower < value)


def curve(observations, energy, descriptor, ranks):
    major = descriptor["major"]
    minimum = Fraction(major[0] * energy, descriptor["frame_lower"])
    known, weighted = 0, Fraction(0)
    results = {"0": ceil(minimum)}
    for index, observed in enumerate(observations, start=1):
        square = observed**2
        known += square
        weighted += Fraction(square, major[index - 1])
        tail = major[index] if index < len(major) else 0
        candidate = (known + tail * (energy - weighted)) / descriptor["frame_lower"]
        minimum = min(minimum, candidate)
        if index in ranks:
            results[str(index)] = ceil(minimum)
    return results


def row_bounds(source, vectors, encoded, descriptor, ranks, prior, spectral):
    rounded = quantize(source)
    residual = [rounded[i] - source[i] for i in range(256)]
    energy = dot(residual, residual)
    assert energy == spectral["residual_energy"]
    measured = [dot(vector, residual) for vector in vectors]
    radius_scale = root_up(energy)
    upper_observed = [abs(dot(codes, residual) * step) + root_up(radius) * radius_scale
                      for step, codes, radius in encoded]
    assert all(abs(exact) <= upper for exact, upper in zip(measured, upper_observed, strict=True))
    exact = curve(measured, energy, descriptor, ranks)
    encoded_bounds = curve(upper_observed, energy, descriptor, ranks)
    floor = {}
    for rank in ranks:
        tail = descriptor["minor"][rank] if rank < len(vectors) else 0
        floor[str(rank)] = max(prior["exact"][1], (tail * energy) // descriptor["frame_upper"])
        assert prior["exact"][1] <= exact[str(rank)] <= encoded_bounds[str(rank)]
    return {"energy": energy, "exact_frame": exact, "int16_frame": encoded_bounds, "ideal_floor": floor}


def issue_counts(rows, old, baseline, grouping, ks, ranks):
    result = Counter()
    start = 0
    for group in grouping:
        stop = start + len(group)
        for label in ("exact", "coordinate1"):
            available = (sum(row["reference"] for row in old[start:stop]) if label == "exact" else
                         sum(row["lower_reference"]["1"] for row in baseline[start:stop]))
            for kind in ("exact_frame", "int16_frame", "ideal_floor"):
                for rank in ranks:
                    ordered = sorted(row[kind][str(rank)] for row in rows[start:stop])
                    for k in ks:
                        allowed = available // k**2
                        saved = 0
                        for next_cost in ordered:
                            allowed -= next_cost
                            if allowed < 0:
                                break
                            saved += 1
                        result[f"{label}/{kind}/{rank}/{k}"] += saved
        start = stop
    assert start == len(rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    parent = json.loads(PARENT.read_bytes())
    old, baseline = archive(EVIDENCE), archive(SPECTRAL)
    assert baseline["parent_sha256"] == sha256(EVIDENCE.read_bytes()).hexdigest()
    ranks = protocol["query_counts"]
    assert protocol["scale_controls"] == ["exact", "coordinate1"] and protocol["projection_bits"] == 16
    positions = [position for cohort in parent["spatial_cohorts"] for position in cohort]
    totals, layers = Counter(), []
    for block, truth, previous in zip(parent["blocks"], old["layers"], baseline["layers"], strict=True):
        assert block == truth["block"] == previous["block"]
        weights, inputs, _ = operands(load(block, positions))
        descriptor, vectors = prepare(weights, protocol["frame_bits"])
        encoded = encode_vectors(vectors, protocol["projection_bits"])
        rows = [row_bounds(source, vectors, encoded, descriptor, ranks, reference, spectral)
                for source, reference, spectral in zip(inputs, truth["rows"], previous["rows"], strict=True)]
        totals.update(issue_counts(rows, truth["rows"], previous["rows"], parent["spatial_cohorts"],
                                   parent["tolerance_divisors"], ranks))
        layers.append({"block": block, "descriptor": descriptor, "rows": rows})
    target.mkdir(parents=True, exist_ok=False)
    result = {"protocol_sha256": sha256(raw).hexdigest(), "spectral_sha256": sha256(SPECTRAL.read_bytes()).hexdigest(),
              "layers": layers, "totals": totals}
    (target / "summary.json.gz").write_bytes(gzip.compress(json.dumps(result, sort_keys=True).encode(), mtime=0))
    print(f"Computed {len(layers)} frames and {len(ranks)} query ranks", flush=True)


if __name__ == "__main__":
    main()
