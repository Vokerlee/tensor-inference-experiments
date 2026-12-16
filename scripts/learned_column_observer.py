"""Compare contiguous mass observers with approximate learned-column classes."""

import argparse
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path

from audit_gemm_rms_periodic import exact_after_rms
from learned_column_observer_inputs import PROTOCOL, captured, expansion
from whole_receiver_bounds import gram


def inner(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def ceil_root(value):
    root = isqrt(value)
    return root + (root * root < value)


def nearest(num, den):
    quotient, rem = divmod(abs(num), den)
    rounded = quotient + (2 * rem > den or (2 * rem == den and quotient % 2))
    return rounded if num >= 0 else -rounded


def partitions(gramian, controls):
    size = len(gramian)
    for label, width, span in controls:
        assert size % width == 0
        if span == 0:
            yield label, [list(range(i, i + width)) for i in range(0, size, width)]
            continue
        window = size if span < 0 else span
        groups = []
        for origin in range(0, size, window):
            remaining = set(range(origin, min(origin + window, size)))
            while remaining:
                root = max(remaining, key=lambda lane: (gramian[lane][lane], -lane))
                choices = sorted(remaining, key=lambda lane: (
                    gramian[lane][lane] + gramian[root][root] - 2 * gramian[lane][root], lane,
                ))
                selected = choices[:width]
                groups.append(sorted(selected))
                remaining.difference_update(selected)
        yield label, groups


def descriptor(columns, g, groups, window, bias):
    owner = {j: i for i, block in enumerate(groups) for j in block}
    scale = len(groups[0])
    assert all(len(group) == scale for group in groups)
    squared_scale = scale**2
    centers = [tuple(sum(terms) for terms in zip(*(columns[j] for j in group), strict=True))
               for group in groups]
    center_gram = [[inner(a, b) for b in centers] for a in centers]
    projections = [[scale * inner(c, x) for c in centers] for x in columns]
    radii = [0] * len(groups)
    residual_spectral = 0
    for i, a in enumerate(projections):
        ci = owner[i]
        row = g[i]
        norm = squared_scale * row[i] - 2 * a[ci] + center_gram[ci][ci]
        radii[ci] = max(radii[ci], ceil_root(norm))
        extent = sum(abs(squared_scale * w - a[owner[j]] - b[ci] + center_gram[ci][owner[j]])
                     for j, (w, b) in enumerate(zip(row, projections, strict=True)))
        residual_spectral = max(residual_spectral, extent)
    addresses = [{lane // window for lane in group} for group in groups]
    extents = [[(min(c), max(c)) for c in zip(*(columns[j] for j in group), strict=True)] for group in groups]
    return {
        "groups": groups,
        "center_scale": scale,
        "center_gram": center_gram,
        "radius": radii,
        "residual_spectral": residual_spectral,
        "bias_dot": [scale * inner(center, bias) for center in centers],
        "bias_norm": squared_scale * inner(bias, bias),
        "routing_touches": sum(map(len, addresses)),
        "max_windows_per_group": max(map(len, addresses)),
        "summary_words": 2 * len(groups),
        "gram_scalar_products": len(groups) * (len(groups) + 1) // 2,
    }, extents


def intervals(vector, desc, extents, bias, includes_bias, global_spectral):
    groups = desc["groups"]
    masses = []
    for group in groups:
        pos = sum(max(vector[j], 0) for j in group)
        neg = sum(max(-vector[j], 0) for j in group)
        masses.append((pos, neg))
    center = [p - m for p, m in masses]
    center_norm = sum(
        a * a * row[i] + 2 * a * sum(row[j] * center[j] for j in range(i))
        for i, (a, row) in enumerate(zip(center, desc["center_gram"], strict=True))
    )
    mode_bias = bias if includes_bias else [0] * len(bias)
    if includes_bias:
        center_norm += 2 * inner(desc["bias_dot"], center) + desc["bias_norm"]
    raw_energy = inner(vector, vector)
    deleted_energy = sum(a * a // len(group) for a, group in zip(center, groups, strict=True))
    radius = sum(r * (p + m) for r, (p, m) in zip(desc["radius"], masses, strict=True))
    spectral = ceil_root(desc["residual_spectral"] * (raw_energy - deleted_energy))
    coord_lo, coord_hi = [], []
    for shift, q in zip(mode_bias, zip(*extents, strict=True), strict=True):
        coord_lo.append(shift + sum(a * p - b * m for (a, b), (p, m) in zip(q, masses, strict=True)))
        coord_hi.append(shift + sum(b * p - a * m for (a, b), (p, m) in zip(q, masses, strict=True)))
    lower = sum(max(a, -b, 0)**2 for a, b in zip(coord_lo, coord_hi, strict=True))
    upper = sum(max(-a, b)**2 for a, b in zip(coord_lo, coord_hi, strict=True))
    center_lo, center_hi = isqrt(center_norm), ceil_root(center_norm)
    limits = {"axis": [lower, upper]}
    scale2 = desc["center_scale"]**2
    for name, margin in (("class_mass", radius), ("class_energy", min(radius, spectral))):
        class_low = max(0, center_lo - margin)**2 // scale2
        class_high = -(-((center_hi + margin)**2) // scale2)
        limits[name] = [max(lower, class_low), min(upper, class_high)]
    limits["global_energy"] = [lower, upper if includes_bias else min(upper, global_spectral * raw_energy)]
    return limits


def rounded(values, bits, width):
    cap = (1 << (bits - 1)) - 1
    blocks = []
    for i in range(0, len(values), width):
        block = values[i:i + width]
        maximum = max(map(abs, block))
        exponent = ((maximum + cap - 1) // cap - 1).bit_length() if maximum else 0
        step = 1 << exponent
        blocks.append([nearest(x, step) * step - x for x in block])
    return blocks


def gram_metrics(matrix, spec, bias):
    columns = list(zip(*matrix, strict=True))
    g = gram(matrix)
    global_ = max(sum(map(abs, row)) for row in g)
    layouts = {}
    for name, groups in partitions(g, spec["partitions"]):
        layouts[name] = descriptor(columns, g, groups, spec["routing_window"], bias)
    return dict(columns=len(columns), distinct_columns=len(set(columns)), spectral_upper=global_), layouts


def finite_rows(spec, matrix, inputs, bias, epsilon, info, geometry, layouts):
    cases = []
    for pos, x in zip(info["selected"], inputs, strict=True):
        baseline = [inner(row, x) + b for row, b in zip(matrix, bias, strict=True)]
        reference_norm = inner(baseline, baseline)
        reference = {name: intervals(x, desc, extents, bias, True, geometry["spectral_upper"])
                     for name, (desc, extents) in layouts.items()}
        for bits in spec["widths"]:
            blocks = rounded(x, bits, spec["physical_k"])
            for mask in range(1, 1 << len(blocks)):
                error = [value if mask & (1 << i) else 0 for i, block in enumerate(blocks) for value in block]
                yerr = [inner(row, error) for row in matrix]
                after = [a + e for a, e in zip(baseline, yerr, strict=True)]
                error_norm = inner(yerr, yerr)
                budgets = {}
                for name, (desc, extents) in layouts.items():
                    bounds = intervals(error, desc, extents, bias, False, geometry["spectral_upper"])
                    budgets[name] = {method: [reference[name][method][0], interval[1]]
                                     for method, interval in bounds.items()}
                cases.append(dict(row=pos, bits=bits, mask=mask, reference=reference_norm, error=error_norm,
                                  exact=[exact_after_rms(baseline, after, epsilon, k)
                                         for k in spec["tolerance_denominators"]], bounds=budgets))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    spec = json.loads(raw)
    actual, inputs, bias, eps, info = captured(spec)
    other, saved = expansion(spec)
    geom, layouts = gram_metrics(actual, spec, bias)
    second, grid = gram_metrics(other, spec, [0] * len(other))
    cases = finite_rows(spec, actual, inputs, bias, eps, info, geom, layouts)
    result = dict(protocol_sha256=sha256(raw).hexdigest(), matched=info, expansion=saved, epsilon=eps,
                  geometry=geom, expansion_geometry=second,
                  layouts={name: row[0] for name, row in layouts.items()},
                  expansion_layouts={name: row[0] for name, row in grid.items()}, cases=cases)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(json.dumps(result, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"matched_rows": len(inputs), "quantized_cases": len(cases)}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
