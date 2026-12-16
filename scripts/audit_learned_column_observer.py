"""Reconstruct class geometry and certify all learned receiver enclosures."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
from math import isqrt
from pathlib import Path

from audit_streamed_rms_receiver import exact_pairs
from learned_column_observer_inputs import PROTOCOL, captured, expansion
from whole_receiver_bounds import gram


def upward(value):
    root = isqrt(value)
    if root**2 == value:
        return root
    return root + 1


def dot(u, v):
    return sum(a * b for a, b in zip(u, v, strict=True))


def layout_checks(weight, bias, geometry, layouts, spec, counts):
    columns = list(zip(*weight, strict=True))
    k = len(columns)
    assert len(set(columns)) == geometry["distinct_columns"] and k == geometry["columns"]
    g = gram(weight)
    assert geometry["spectral_upper"] == max(sum(abs(x) for x in row) for row in g)
    data = {}
    for label, width, span in spec["partitions"]:
        saved = layouts[label]
        groups = saved["groups"]
        assert sorted(j for group in groups for j in group) == list(range(k))
        assert all(len(group) == width for group in groups)
        if span == 0:
            assert groups == [list(range(i, i + width)) for i in range(0, k, width)]
        else:
            window = span if span > 0 else k
            for start in range(0, k, window):
                choices = [group for group in groups if start <= group[0] < start + window]
                remaining = set(range(start, min(start + window, k)))
                for group in choices:
                    pivot = min(remaining, key=lambda lane: (-g[lane][lane], lane))
                    distance_order = sorted((g[i][i] - 2 * g[i][pivot], i) for i in remaining)
                    assert group == sorted(i for _, i in distance_order[:width])
                    remaining.difference_update(group)
                assert not remaining
        routing = [{j // spec["routing_window"] for j in group} for group in groups]
        assert saved["routing_touches"] == sum(map(len, routing))
        assert saved["max_windows_per_group"] == max(map(len, routing))
        assert saved["summary_words"] == 2 * len(groups)
        assert saved["gram_scalar_products"] == len(groups) * (len(groups) + 1) // 2
        assert saved["center_scale"] == width
        centers = [tuple(sum(column) for column in zip(*(columns[j] for j in group), strict=True))
                   for group in groups]
        assert saved["center_gram"] == [[dot(a, b) for b in centers] for a in centers]
        assert saved["bias_dot"] == [width * dot(bias, w) for w in centers]
        assert saved["bias_norm"] == width * width * dot(bias, bias)
        residuals = [None] * k
        radii = []
        extrema = []
        for selected, center in zip(groups, centers, strict=True):
            for j in selected:
                residuals[j] = tuple(width * u - v for u, v in zip(columns[j], center, strict=True))
            assert all(sum(column) == 0 for column in zip(*(residuals[j] for j in selected), strict=True))
            radii.append(upward(max(dot(residuals[j], residuals[j]) for j in selected)))
            extrema.append([(min(col), max(col)) for col in zip(*(columns[j] for j in selected), strict=True)])
        residual_matrix = list(zip(*residuals, strict=True))
        residual_gram = gram(residual_matrix)
        assert radii == saved["radius"]
        assert max(sum(abs(x) for x in row) for row in residual_gram) == saved["residual_spectral"]
        data[label] = (centers, extrema)
        counts["checked_partitions"] += 1
        counts["checked_gram_rows"] += k
    return data


def enclosed(values, desc, centers, extrema, bias, spectral, reference):
    negative, positive, signed = [], [], []
    energy = 0
    for group in desc["groups"]:
        vector = [values[j] for j in group]
        p = sum(v for v in vector if v > 0)
        n = sum(v for v in vector if v < 0)
        positive.append(p)
        negative.append(n)
        signed.append(p + n)
        energy += sum(x * x for x in vector)
    offset = bias if reference else [0] * len(bias)
    lower, upper = 0, 0
    for b, coefficients in zip(offset, zip(*extrema, strict=True), strict=True):
        x = b + sum(a * p + z * n for (a, z), p, n in zip(coefficients, positive, negative, strict=True))
        y = b + sum(z * p + a * n for (a, z), p, n in zip(coefficients, positive, negative, strict=True))
        if x * y > 0:
            lower += min(x * x, y * y)
        upper += max(x * x, y * y)
    scale = desc["center_scale"]
    center = [scale * b + dot(row, signed) for b, row in zip(offset, zip(*centers, strict=True), strict=True)]
    norm = dot(center, center)
    correction = sum(r * (p - n) for r, p, n in zip(desc["radius"], positive, negative, strict=True))
    centered = sum(Fraction(sum(values[i]**2 for i in selected))
                   - Fraction(s**2, len(selected)) for selected, s in zip(desc["groups"], signed, strict=True))
    product_ = centered * desc["residual_spectral"]
    # Producer rounds each removed mean energy down separately.
    lost_rounding = sum(Fraction(s**2, len(selected)) % 1 for selected, s in zip(desc["groups"], signed, strict=True))
    assert centered + lost_rounding == energy - sum(s * s // len(group)
                                                   for s, group in zip(signed, desc["groups"], strict=True))
    radicand = product_ + lost_rounding * desc["residual_spectral"]
    assert radicand.denominator == 1
    premium_radius = upward(radicand.numerator)
    result = {"axis": [lower, upper]}
    for name, radius in (("class_mass", correction), ("class_energy", min(correction, premium_radius))):
        lower_norm = Fraction(max(0, isqrt(norm) - radius)**2, scale**2)
        upper_norm = Fraction((upward(norm) + radius)**2, scale**2)
        result[name] = [max(lower, lower_norm.numerator // lower_norm.denominator),
                        min(upper, -(-upper_norm.numerator // upper_norm.denominator))]
    result["global_energy"] = [lower, upper if reference else min(upper, energy * spectral)]
    return result


def quantizer(row, limit_bits, width):
    qmax = 2 ** (limit_bits - 1) - 1
    blocks = []
    for at in range(0, len(row), width):
        block = row[at:at + width]
        magnitude = max(map(abs, block))
        step = 1
        while step * qmax < magnitude:
            step *= 2
        errors = [step * round(Fraction(value, step)) - value for value in block]
        assert all(abs((value + e) // step) <= qmax for value, e in zip(block, errors, strict=True))
        blocks.append(errors)
    return blocks


def finite_checks(cases, matrix, inputs, bias, epsilon, info, spec, geometry, saved, layouts, counts):
    expected_cases = iter(cases)
    totals = {}
    spectral = geometry["spectral_upper"]
    for selected, x in zip(info["selected"], inputs, strict=True):
        reference = [b + dot(row, x) for row, b in zip(matrix, bias, strict=True)]
        norm = dot(reference, reference)
        reference_bounds = {
            name: enclosed(x, saved[name], centers, extents, bias, spectral, True)
            for name, (centers, extents) in layouts.items()
        }
        for width in spec["widths"]:
            residual = quantizer(x, width, spec["physical_k"])
            for mask in range(1, 1 << len(residual)):
                archive = next(expected_cases)
                assert (archive["row"], archive["bits"], archive["mask"]) == (selected, width, mask)
                delta = [e if mask & (1 << j) else 0 for j, vector in enumerate(residual) for e in vector]
                error = [dot(row, delta) for row in matrix]
                y = [r + e for r, e in zip(reference, error, strict=True)]
                error_norm = dot(error, error)
                assert norm == archive["reference"] and error_norm == archive["error"]
                truth = [exact_pairs(reference, y, epsilon, k) for k in spec["tolerance_denominators"]]
                assert truth == archive["exact"]
                counts["quantized_cases"] += 1
                for k, passes in zip(spec["tolerance_denominators"], truth, strict=True):
                    stats = totals.setdefault(f"{width}/{k}", Counter())
                    stats["masks"] += 1
                    stats["exact_rms"] += passes
                    stats["exact_tangent"] += 4 * k**4 * error_norm <= (4 * k * k - 1) * (epsilon + norm)
                    for name, (centers, extents) in layouts.items():
                        bounds = enclosed(delta, saved[name], centers, extents, bias, spectral, False)
                        for method, point in bounds.items():
                            lower = reference_bounds[name][method][0]
                            upper = point[1]
                            assert lower <= norm and error_norm <= upper
                            assert archive["bounds"][name][method] == [lower, upper]
                            admitted = 4 * k**4 * upper <= (4 * k * k - 1) * (epsilon + lower)
                            assert not admitted or passes
                            stats[f"{name}/{method}"] += admitted
    assert next(expected_cases, None) is None
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    directory = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    spec = json.loads(raw)
    data = json.loads(gzip.decompress((directory / "summary.json.gz").read_bytes()))
    assert sha256(raw).hexdigest() == data["protocol_sha256"]
    weight, inputs, bias, epsilon, info = captured(spec)
    assert data["matched"] == info and data["epsilon"] == epsilon
    counts = Counter()
    layouts = layout_checks(weight, bias, data["geometry"], data["layouts"], spec, counts)
    expanded, identity = expansion(spec)
    assert identity == data["expansion"]
    layout_checks(expanded, [0] * len(expanded), data["expansion_geometry"], data["expansion_layouts"], spec, counts)
    totals = finite_checks(data["cases"], weight, inputs, bias, epsilon, info, spec, data["geometry"],
                           data["layouts"], layouts, counts)
    summary = dict(counts=counts, totals=totals, data_shapes=[data["geometry"], data["expansion_geometry"]])
    (directory / "audit.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
