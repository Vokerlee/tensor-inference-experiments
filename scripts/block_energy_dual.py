"""Compile spectral bounds that use perturbation energy by physical block."""

import argparse
from fractions import Fraction
import gzip
import io
from itertools import product
import json
from math import isqrt, lcm
from pathlib import Path
from zipfile import ZipFile

from learned_column_observer import inner, rounded
from learned_column_observer_inputs import ROOT, checked
from receiver_probes import energies, inputs, left_project, measurements, output_grams


PROTOCOL = ROOT / "data/block-energy-dual-20261216/protocol.json"


def frozen_inputs():
    protocol = json.loads(PROTOCOL.read_bytes())
    payload = checked(protocol["prior_archive"], protocol["prior_sha256"])
    with ZipFile(io.BytesIO(payload)) as archive:
        prior = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    _, spec, _, captured = inputs()
    assert captured[-1] == prior["matched"]
    return protocol, prior, spec, captured


def menus(block_count, weights):
    for mask in range(1, 1 << block_count):
        blocks = tuple(i for i in range(block_count) if mask & (1 << i))
        yield mask, blocks, [choice for choice in product(weights, repeat=len(blocks)) if min(choice) == 1]


def scaled_sum(grams, blocks, weights, divisor):
    return [
        [sum((divisor // w) * g for w, g in zip(weights, entries, strict=True))
         for entries in zip(*rows, strict=True)]
        for rows in zip(*(grams[j] for j in blocks), strict=True)
    ]


def symmetric_square(gram):
    lower = [[inner(row, other) for other in gram[:i + 1]] for i, row in enumerate(gram)]
    return [row + [lower[j][i] for j in range(i + 1, len(gram))] for i, row in enumerate(lower)]


def ceil_sqrt(value):
    root = isqrt(value)
    return root + (root * root < value)


def spectral(gram, powers):
    assert powers == [1, 2, 4]
    # The infinity norm bounds the spectral radius of each exact power.
    square = symmetric_square(gram)
    fourth = symmetric_square(square)
    norms = [max(sum(map(abs, row)) for row in matrix) for matrix in (gram, square, fourth)]
    caps = [norms[0], ceil_sqrt(norms[1]), ceil_sqrt(ceil_sqrt(norms[2]))]
    # An integer Rayleigh witness bounds the optimal spectral scalar from below.
    pivot = max(range(len(gram)), key=lambda j: gram[j][j])
    vector = fourth[pivot]
    denominator = inner(vector, vector)
    numerator = inner(vector, [inner(row, vector) for row in gram])
    return dict(norms=norms, upper=min(caps), rayleigh=[numerator, denominator], pivot=pivot)


def build_bounds(matrix, spec, protocol, coordinate):
    grams = output_grams(matrix, spec["physical_k"])
    directions = [record["direction"] for record in coordinate["records"]]
    projected = [left_project(list(zip(*left_project(gram, directions, 1), strict=True)), directions, 1)
                 for gram in grams]
    divisor = lcm(*protocol["block_weights"])
    result = {}
    for name, stack in (("plain", grams), ("projected", projected)):
        result[name] = {
            str(mask): [dict(weights=weights, **spectral(scaled_sum(stack, blocks, weights, divisor),
                                                       protocol["matrix_powers"]))
                        for weights in choices]
            for mask, blocks, choices in menus(len(grams), protocol["block_weights"])
        }
    return result, divisor


def dual_bounds(entries, energy, divisor):
    candidates = []
    floor = []
    for record in entries:
        weighted_energy = inner(record["weights"], energy)
        candidates.append(Fraction(record["upper"] * weighted_energy, divisor))
        numerator, denominator = record["rayleigh"]
        assert denominator > 0
        floor.append(Fraction(numerator * weighted_energy, denominator * divisor))
    return candidates[0], min(candidates), min(floor)


def measure(prior, spec, captures, geometry, divisor):
    _, rows, _, _, info = captures
    width = spec["physical_k"]
    coordinate = prior["profiles"]["coordinate"]
    cases = []
    old = iter(prior["cases"])
    for row_id, x in zip(info["selected"], rows, strict=True):
        for bits in spec["widths"]:
            residuals = rounded(x, bits, width)
            energy = [inner(block, block) for block in residuals]
            pooled = [value for block in residuals for value in block]
            obs = measurements(pooled, coordinate, width, True, False)
            for mask in range(1, 1 << len(energy)):
                base = next(old)
                assert (row_id, bits, mask) == (base["row"], base["bits"], base["mask"])
                active_energy = [e for j, e in enumerate(energy) if mask & (1 << j)]
                _, projection = energies(obs, mask)
                # Coordinate probes have unit norm, so projection is integral.
                assert coordinate["denominator"] == 1
                plain_uniform, plain_dual, plain_floor = dual_bounds(
                    geometry["plain"][str(mask)], active_energy, divisor)
                proj_uniform, proj_dual, proj_floor = dual_bounds(
                    geometry["projected"][str(mask)], active_energy, divisor)
                bounds = {
                    "previous": base["bounds"]["coordinate/int8"][1],
                    "uniform_power": min(plain_uniform, proj_uniform + projection),
                    "weighted_power": min(plain_dual, proj_dual + projection),
                    "menu_spectral_floor": min(plain_floor, proj_floor + projection),
                }
                upper = {key: -(-Fraction(value).numerator // Fraction(value).denominator)
                         for key, value in bounds.items()}
                assert upper["weighted_power"] <= upper["uniform_power"] <= upper["previous"]
                cases.append(dict(row=row_id, bits=bits, mask=mask, energies=active_energy,
                                  upper=upper, projection=projection,
                                  reference_lower=base["bounds"]["coordinate/int8"][0]))
    assert next(old, None) is None
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol, prior, spec, captures = frozen_inputs()
    geometry, divisor = build_bounds(captures[0], spec, protocol, prior["profiles"]["coordinate"])
    cases = measure(prior, spec, captures, geometry, divisor)
    result = dict(geometry=geometry, divisor=divisor, cases=cases)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(json.dumps(result, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"cases": len(cases), "calibrated_matrices": sum(len(choices) for family in geometry.values()
                                                                   for choices in family.values())}), flush=True)


if __name__ == "__main__":
    main()
