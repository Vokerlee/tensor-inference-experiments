"""Independently replay block-energy certificates and the native error test."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from itertools import product
import json
from math import ceil, floor, isqrt
from pathlib import Path
from statistics import median

from audit_learned_column_observer import dot, quantizer
from audit_receiver_probes import projection_interval, verify_profile
from audit_streamed_rms_receiver import exact_pairs
from block_energy_dual import frozen_inputs


def matrix_product(left, right):
    columns = list(zip(*right, strict=True))
    return [[dot(row, column) for column in columns] for row in left]


def real_block_grams(matrix, width, removed):
    independent = [[0] * len(row) if i in removed else row for i, row in enumerate(matrix)]
    return [matrix_product([row[i:i + width] for row in independent],
                           list(zip(*(row[i:i + width] for row in independent), strict=True)))
            for i in range(0, len(independent[0]), width)]


def verify_spectral(record, gram, power):
    magnitudes = []
    actual = gram
    for degree in power:
        magnitudes.append(max(sum(abs(value) for value in row) for row in actual))
        if degree != power[-1]:
            actual = matrix_product(actual, actual)
    assert record["norms"] == magnitudes
    cap = record["upper"]
    assert any(cap**degree >= norm for degree, norm in zip(power, magnitudes, strict=True))
    assert all((cap - 1)**degree < norm for degree, norm in zip(power, magnitudes, strict=True))
    vector = actual[record["pivot"]]
    denominator = dot(vector, vector)
    numerator = sum(gram[i][j] * vi * vj for i, vi in enumerate(vector) for j, vj in enumerate(vector))
    assert denominator > 0 and 0 <= numerator <= cap * denominator
    assert record["rayleigh"] == [numerator, denominator]


def verify_geometry(output, protocol, spec, matrix, coordinate):
    assert protocol["block_weights"] == [1, 4] and protocol["matrix_powers"] == [1, 2, 4]
    assert output["divisor"] == 4 and set(output["geometry"]) == {"plain", "projected"}
    assert all(len(q["direction"]) == 1 for q in coordinate["records"])
    removed = {q["direction"][0][0] for q in coordinate["records"]}
    count = 0
    ratios = {"plain": [], "projected": []}
    for name in output["geometry"]:
        grams = real_block_grams(matrix, spec["physical_k"], removed if name == "projected" else set())
        assert len(grams) == 3
        assert set(output["geometry"][name]) == {str(mask) for mask in range(1, 8)}
        for mask in range(1, 8):
            active = [g for j, g in enumerate(grams) if mask & (1 << j)]
            possible = [w for w in product((1, 4), repeat=len(active)) if 1 in w]
            records = output["geometry"][name][str(mask)]
            for choice, record in zip(possible, records, strict=True):
                assert tuple(record["weights"]) == choice
                expected = [[sum((4 if w == 1 else 1) * g[i][j] for w, g in zip(choice, active, strict=True))
                             for j in range(len(matrix))] for i in range(len(matrix))]
                verify_spectral(record, expected, protocol["matrix_powers"])
                count += 1
                if all(w == 1 for w in choice):
                    ratios[name].append(float(Fraction(record["upper"], record["norms"][0])))
    return count, {key: dict(min=min(values), max=max(values)) for key, values in ratios.items()}


def weighted_energy(record, energy):
    return sum(e for e, w in zip(energy, record["weights"], strict=True) if w == 1) + 4 * sum(
        e for e, w in zip(energy, record["weights"], strict=True) if w == 4
    )


def expected_bounds(table, mask, energy, projection):
    uniform = []
    best = []
    spectral_floor = []
    for name, by_mask in table.items():
        shift = projection if name == "projected" else 0
        caps = []
        lower = []
        for record in by_mask[str(mask)]:
            charged = weighted_energy(record, energy)
            caps.append(Fraction(charged * record["upper"], 4) + shift)
            numerator, denominator = record["rayleigh"]
            lower.append(Fraction(charged * numerator, 4 * denominator) + shift)
            if set(record["weights"]) == {1}:
                uniform.append(caps[-1])
        best.append(min(caps))
        spectral_floor.append(min(lower))
    return dict(uniform_power=ceil(min(uniform)), weighted_power=ceil(min(best)),
                menu_spectral_floor=ceil(min(spectral_floor)))


def verify_cases(output, prior, spec, captures, coordinate, directions):
    matrix, rows, bias, eps, info = captures
    geometry = output["geometry"]
    old_cases, cases = iter(prior["cases"]), iter(output["cases"])
    counts = Counter()
    width = spec["physical_k"]
    improvements = {}
    for row_id, x in zip(info["selected"], rows, strict=True):
        reference = [dot(row, x) + b for row, b in zip(matrix, bias, strict=True)]
        r = dot(reference, reference)
        lo, _ = projection_interval(x, reference, coordinate["records"], directions, 1, width, False, True)
        for bits in spec["widths"]:
            residuals = quantizer(x, bits, width)
            for mask in range(1, 8):
                case = next(cases)
                old = next(old_cases)
                assert [old[k] for k in ("row", "bits", "mask")] == [row_id, bits, mask]
                assert [case[k] for k in ("row", "bits", "mask")] == [row_id, bits, mask]
                chosen = [block for j, block in enumerate(residuals) if mask & (1 << j)]
                error = [x for j, b in enumerate(residuals) for x in (b if mask & (1 << j) else [0] * width)]
                actual = [dot(w, error) for w in matrix]
                e = dot(actual, actual)
                assert [r, e] == [old["reference"], old["error"]]
                energy = [dot(b, b) for b in chosen]
                _, projection = projection_interval(error, actual, coordinate["records"], directions,
                                                    1, width, False, False)
                assert case["energies"] == energy and case["projection"] == projection
                assert case["reference_lower"] == floor(lo) == old["bounds"]["coordinate/int8"][0]
                bounds = expected_bounds(geometry, mask, energy, projection)
                bounds["previous"] = old["bounds"]["coordinate/int8"][1]
                assert case["upper"] == bounds
                assert e <= bounds["weighted_power"] <= bounds["uniform_power"] <= bounds["previous"]
                assert bounds["menu_spectral_floor"] <= bounds["weighted_power"]
                for key in ("uniform_power", "weighted_power"):
                    improvements.setdefault(f"{bits}/{key}", []).append(float(Fraction(bounds[key], bounds["previous"])))
                after = [y + a for y, a in zip(reference, actual, strict=True)]
                for tol, saved_truth in zip(spec["tolerance_denominators"], old["exact"], strict=True):
                    truth = exact_pairs(reference, after, eps, tol)
                    assert truth == saved_truth
                    prefix = f"{bits}/{tol}"
                    counts[f"{prefix}/cases"] += 1
                    counts[f"{prefix}/exact_visible"] += truth
                    counts[f"{prefix}/exact_error"] += (4 * tol**4 * e <= (4 * tol**2 - 1) * (eps + floor(lo)))
                    for name, cap in bounds.items():
                        admitted = 4 * tol**4 * cap <= (4 * tol**2 - 1) * (eps + floor(lo))
                        if name != "menu_spectral_floor":
                            assert not admitted or truth
                        counts[f"{prefix}/{name}"] += admitted
                        if admitted:
                            counts[f"{prefix}/{name}/mask{mask}"] += 1
    assert next(old_cases, None) is None and next(cases, None) is None
    return counts, {k: dict(min=min(v), median=median(v), max=max(v)) for k, v in improvements.items()}


def integrality_gap():
    columns = [(1, -1, 0), (0, 1, -1), (-1, 0, 1)]
    gram = matrix_product(columns, list(zip(*columns, strict=True)))
    assert gram == [[3 * (i == j) - 1 for j in range(3)] for i in range(3)]
    discrete = {}
    for n in (2, 3):
        discrete[str(n)] = max(sum((sum(sign * columns[j][k] for j, sign in enumerate(choice)))**2
                                  for k in range(3)) for choice in product((-1, 1), repeat=n))
    # With all three blocks, G / 2 is feasible for the SDP and attains 9.
    # The dual point 3 I - G is the all-ones matrix.
    sdp_value = sum(value**2 for row in gram for value in row) // 2
    assert sdp_value == 9 and discrete == {"2": 6, "3": 8}
    assert all(3 * (i == j) - gram[i][j] == 1 for i in range(3) for j in range(3))
    return dict(exact=discrete, three_block_sdp=sdp_value, two_block_dual=6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    arg = parser.parse_args()
    protocol, prior, spec, captures = frozen_inputs()
    result = json.loads(gzip.decompress((arg.directory / "summary.json.gz").read_bytes()))
    coordinate = prior["profiles"]["coordinate"]
    directions = verify_profile(captures[0], captures[2], coordinate,
                                {"output_group": 16, "coefficient_bits": 8}, spec, "coordinate")
    verified, ratios = verify_geometry(result, protocol, spec, captures[0], coordinate)
    counts, improvements = verify_cases(result, prior, spec, captures, coordinate, directions)
    summary = dict(geometry_certificates=verified, ratios_power_to_row_sum=ratios,
                   ratios_case_to_prior=improvements, counts=counts, discrete_control=integrality_gap())
    (arg.directory / "audit.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
