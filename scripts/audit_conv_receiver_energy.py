"""Verify the shared input map and all receiving-energy bounds."""

import argparse
from collections import Counter
import gzip
from itertools import product
import json
from math import isqrt
from pathlib import Path

from audit_conv_budgeted_issues import AXIS, block_inputs, round_independently
from conv_receiver_energy import inputs


TAPS = [4 * (y + dy) + x + dx
        for y, x, dy, dx in product(range(2), range(2), range(3), range(3))]


def inner(a, b):
    return sum(a[i] * b[i] for i in range(len(a)))


def actual_blocks(raw, out, family, path, bits):
    prepared = []
    for source, weights, leg in block_inputs(raw, out, family, path):
        _, error = round_independently(source, bits)
        matrix = [[2 * s * c for c in row] for row in weights for s in leg]
        prepared.append((matrix, error, leg))
    return prepared


def shared_blocks(direct, planes):
    shared = []
    # Compose the inverse, channel products and exact input transform by
    # pulling each prepared coordinate back onto a single spatial pixel.
    for p in range(16):
        gather = [j for j, q in enumerate(TAPS) if q == p]
        input_row, error, _ = direct[gather[0]]
        coeff = [[0] * len(error) for _ in input_row]
        for j, (matrix, _, _) in enumerate(planes):
            a, b = divmod(j, 4)
            y, x = divmod(p, 4)
            gain = dict(AXIS[a]).get(y, 0) * dict(AXIS[b]).get(x, 0)
            if gain:
                for i, row in enumerate(matrix):
                    coeff[i] = [old + gain * weight for old, weight in zip(coeff[i], row, strict=True)]
        for i, row in enumerate(coeff):
            assert row == [sum(direct[j][0][i][k] for j in gather) for k in range(len(error))]
        shared.append((coeff, error, None))
    return shared


def spectral(matrix):
    # Independently evaluate both induced infinity norms, then compare
    # integer coefficients without a floating spectral estimate.
    one = max(sum(abs(x) for x in row) for row in matrix)
    two = max(sum(abs(sum(x * y for x, y in zip(a, b, strict=True))) for b in matrix) for a in matrix)
    ceil_square = isqrt(two)
    if ceil_square**2 != two:
        ceil_square += 1
    return min(one, ceil_square)


def blend(grams, indices):
    size = len(grams[0])
    return [[sum(grams[j][i][k] for j in indices) for k in range(size)] for i in range(size)]


def radii(diagonal, energy, indices):
    lower, upper = [], []
    for row in zip(*(diagonal[j] for j in range(len(diagonal))), strict=True):
        low = high = 0
        for j in indices:
            radicand = row[j] * energy[j]
            lower_j = isqrt(radicand)
            low += lower_j
            high += lower_j + int(lower_j**2 < radicand)
        lower.append(low)
        upper.append(high)
    return lower, upper


def contrast(vector):
    return [left - right for left, right in zip(vector[::2], vector[1::2], strict=True)]


def packet_geometry(prepared):
    grams = [[[inner(a, b) for b in matrix] for a in matrix] for matrix, _, _ in prepared]
    diagonal = [[matrix[i][i] for i in range(len(matrix))] for matrix in grams]
    difference = [[sum((x - y)**2 for x, y in zip(matrix[i], matrix[i + 1], strict=True))
                   for i in range(0, len(matrix), 2)] for matrix, _, _ in prepared]
    return grams, diagonal, difference


def families(prepared, path):
    groups = {}
    for j, (_, _, gain) in enumerate(prepared):
        if path == "winograd":
            a, b = divmod(j, 4)
            label = (a in (0, 3), b in (0, 3))
        else:
            label = j // 9
        if path == "winograd":
            assert all(inner(gain, prepared[i][2]) == 0 for i in groups.get(label, []))
        groups.setdefault(label, []).append(j)
    return groups


def audit_path(saved, prepared, path, reference, copy=None):
    grams, diagonal, difference = packet_geometry(prepared)
    groups = families(prepared, path)
    ec = [inner(e, e) for _, e, _ in prepared]
    assert ec == saved["energies"]
    delta_vectors = [[inner(a, e) for a in m] for m, e, _ in prepared]
    if path == "winograd":
        per_packet_cap = list(map(spectral, grams))
    assert sorted(saved["order"]) == list(range(len(prepared)))
    if copy is not None:
        _, copied, contrast_copy = packet_geometry(copy)
        ec_copy = [inner(e, e) for _, e, _ in copy]
    for prefix, stage in enumerate(saved["stages"]):
        active = saved["order"][:prefix]
        assert len(active) == prefix
        err = [sum(delta_vectors[j][i] for j in active) for i in range(len(reference))]
        g = blend(grams, active)
        pooled = spectral(g) * sum(ec[j] for j in active)
        separate = pooled
        if path == "im2col":
            partitions = [[j for j in indices if j in active] for indices in groups.values()]
            separate = sum(spectral(blend(grams, part)) * sum(ec[j] for j in part) for part in partitions)
        if path == "winograd":
            norms = []
            for indices in groups.values():
                radius = sum(per_packet_cap[j] * ec[j] for j in indices if j in active)
                sqr = isqrt(radius)
                norms.append(sqr + int(sqr * sqr < radius))
            separate = sum(norms)**2
        assert stage["pooled"] == pooled and stage["structured"] == separate
        rb = radii(diagonal, ec, active)
        cb = radii(difference, ec, active)
        for channel in ("pre", "contrast", "relu", "threshold"):
            l2_cap = None if channel == "contrast" else min(pooled, separate)
            lo, hi = cb if channel == "contrast" else rb
            actual = contrast(err) if channel == "contrast" else err
            if channel in ("relu", "threshold"):
                z = [x if channel == "relu" else x - reference[4 * (i // 4) + 1]
                     for i, x in enumerate(reference)]
                actual = [max(0, a + b) - max(0, a) for a, b in zip(z, err, strict=True)]
                lo = [max(abs(max(0, x + d) - max(0, x)) for d in (-radius, radius))
                      for x, radius in zip(z, lo, strict=True)]
                hi = [max(abs(max(0, x + d) - max(0, x)) for d in (-radius, radius))
                      for x, radius in zip(z, hi, strict=True)]
            upper = inner(hi, hi)
            if l2_cap is not None:
                upper = min(upper, l2_cap)
            assert stage[channel] == [max(lo), max(hi), max(map(abs, actual)), upper, inner(actual, actual)]
            assert inner(actual, actual) <= upper and max(map(abs, actual)) <= max(hi)
        if copy is not None:
            indices = [j for j, p in enumerate(TAPS) if p in active]
            assert radii(copied, ec_copy, indices) == rb
            assert stage["independent_copy_contrast"] == max(radii(contrast_copy, ec_copy, indices)[1])
    assert len(saved["stages"]) == len(prepared) + 1


def summarize(cases, denominators, outputs):
    values = Counter()
    paths = ("im2col", "winograd", "shared")
    for item in cases:
        for path in paths:
            stages = item[path]["stages"]
            prefix = f"{item['bits']}/{path}"
            values[f"{prefix}/cases"] += 1
            values[f"{prefix}/structured_wins"] += sum(row["structured"] < row["pooled"] for row in stages)
            for scope in ("pre", "relu", "threshold", "contrast"):
                sample = [stage[scope] for stage in stages]
                for denom in denominators:
                    name = f"{prefix}/{scope}/{denom}"
                    amp = item["amplitude"]
                    # Normalize all scopes by the same reference amplitude.
                    width = outputs * (2 if scope == "contrast" else 4)
                    bounds = [max(i for i, row in enumerate(sample) if row[j] * denom <= amp)
                              for j in range(3)]
                    values[f"{name}/linf_prefix_guaranteed"] += bounds[1]
                    values[f"{name}/linf_prefix_realized"] += bounds[2]
                    values[f"{name}/linf_prefix_ambiguities"] += bounds[0] != bounds[1]
                    values[f"{name}/l2_prefix_guaranteed"] += max(
                        i for i, row in enumerate(sample) if row[3] * denom**2 <= amp**2 * width)
                    values[f"{name}/l2_prefix_realized"] += max(
                        i for i, row in enumerate(sample) if row[4] * denom**2 <= amp**2 * width)
                    for suffix, is_certified in (
                        ("full_linf", sample[-1][1] * denom <= amp),
                        ("full_linf_realized", sample[-1][2] * denom <= amp),
                    ):
                        values[f"{name}/{suffix}"] += is_certified
            if path == "shared":
                values[f"{prefix}/strict_shared_contrast"] += sum(
                    row["contrast"][1] < row["independent_copy_contrast"] for row in stages)
                values[f"{prefix}/strict_shared_contrast_full"] += (
                    stages[-1]["contrast"][1] < stages[-1]["independent_copy_contrast"])
                for denom in denominators:
                    values[f"{prefix}/contrast/{denom}/full_independent_copy_linf"] += (
                        stages[-1]["independent_copy_contrast"] * denom <= item["amplitude"])
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    arg = parser.parse_args()
    protocol, source, archived, captures = inputs()
    indexed = {(tuple(row["key"]), row["family"], row["bits"], row["path"]): row for row in archived}
    result = json.loads(gzip.decompress((arg.directory / "summary.json.gz").read_bytes()))
    assert 2 * len(result["cases"]) == len(archived)
    ids = set()
    for case in result["cases"]:
        key, family, bits = tuple(case["key"]), case["family"], case["bits"]
        assert (key, family, bits) not in ids
        ids.add((key, family, bits))
        raw = captures[key]
        direct = actual_blocks(raw, source["active_outputs"], family, "im2col", bits)
        planes = actual_blocks(raw, source["active_outputs"], family, "winograd", bits)
        shared = shared_blocks(direct, planes)
        reference = indexed[key, family, bits, "im2col"]["reference"]
        assert reference == indexed[key, family, bits, "winograd"]["reference"]
        assert case["amplitude"] == indexed[key, family, bits, "im2col"]["amplitude"]
        for path in ("im2col", "winograd"):
            old = indexed[key, family, bits, path]
            assert case[path]["order"] == old["order"]
            for row in old["stats"]:
                assert case[path]["stages"][row["prefix"]][row["receiver"]][2] == row["bounds"][-1]
        assert case["shared"]["order"] == list(dict.fromkeys(TAPS[j] for j in case["im2col"]["order"]))
        audit_path(case["im2col"], direct, "im2col", reference)
        audit_path(case["winograd"], planes, "winograd", reference)
        audit_path(case["shared"], shared, "shared", reference, direct)
    stats = summarize(result["cases"], protocol["denominators"], source["active_outputs"])
    summary = dict(paired_cases=len(ids), statistics=stats,
                   prefixes=sum(len(row[path]["stages"]) for row in result["cases"]
                                for path in ("im2col", "winograd", "shared")))
    (arg.directory / "audit.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"paired_cases": summary["paired_cases"], "prefixes": summary["prefixes"]}), flush=True)


if __name__ == "__main__":
    main()
