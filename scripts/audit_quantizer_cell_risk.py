"""Replay cell-informed relative certificates at matched hardware receiving cuts."""

import argparse
from collections import Counter
import gzip
from itertools import product
import json
from math import lcm
from pathlib import Path

import numpy as np

from audit_receiver_partitions import fixtures, frozen_pairs, positions
from cell_quadratic_majorant import solve as joint_cell_upper
from contrast_operand_lowering import cover, quantize, rnd_div
from dyadic_partition_receiver import relative_risk
from dyadic_signed_observer import exact_outputs, prepare, square_norm
from dyadic_signed_packet_ceiling import packet_signs
from interval_relative_risk import upper_risk
from packet_residual_envelope import packet_gram, partition
from quantizer_cell_support import intervals, signed_cell
from quantizer_cell_reflections import alternate, reflect
from receiver_column_partitions import compile_partitions


ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (0, 24)
HEADS = (1, 4, 8)
FORMATS = (8, 4)
DIVISORS = (16, 32, 64, 128)


def controls():
    checked = 0
    for raw, bits in product(product(range(-24, 25, 4), repeat=2), (3, 4)):
        codes = quantize(raw, bits)
        stride = 1 << cover(raw, bits)
        signs = (-1, 1)
        lo, hi = signed_cell(raw, codes, bits, ((0, 2),), signs, False)
        peak_lo, peak_hi = signed_cell(raw, codes, bits, ((0, 2),), signs, True)
        for lane in range(2):
            for value in range(codes[lane]-stride, codes[lane]+stride+1):
                residual = signs[lane]*(codes[lane]-value)
                same_cell = stride * rnd_div(value, stride) == codes[lane]
                assert (lo[lane] <= residual <= hi[lane]) == same_cell
                assert (peak_lo[lane] <= residual <= peak_hi[lane]) == (same_cell and abs(value) <= max(map(abs, raw)))
                checked += 2
    groups = ((0, 1), (2, 3))
    labels = (0, 0, 1, 1)
    axes = np.asarray(((1., -1., 0., 0.), (0., 0., 1., -1.))) / np.sqrt(2)
    for low, high in (([-.1, -.3, -.9, -.9], [.3, .1, .9, .9]),
                      ([.1, -.9, -.4, -.4], [.9, -.1, .4, .4])):
        a, b = intervals(axes, np.asarray(low), np.asarray(high), groups, labels)
        assert np.all(a[:, 0] <= b[:, 0]) and np.all(a[:, 1] >= b[:, 1])
        center = np.asarray((.01, -.02))
        widths = np.asarray((.25, .08))
        candidate = np.asarray((0., 1.))
        cap = upper_risk(center, widths, candidate, 5, b)
        for i, j in product(range(-9, 10), repeat=2):
            delta = np.asarray((i, -i, j, -j)) / 10
            if not (np.all(delta >= low) and np.all(delta <= high) and delta@delta <= 1):
                continue
            coordinates = axes @ delta
            assert np.all(coordinates >= b[:, 0]-1e-12) and np.all(coordinates <= b[:, 1]+1e-12)
            error = center + widths*coordinates
            assert 25*(error@error) - ((candidate-error)@(candidate-error)) <= cap + 1e-10
            checked += 1
    cap = upper_risk(np.zeros(2), np.asarray((.25, 0.)), np.asarray((0., 1.)), 5, np.asarray(((-.5, .5),)))
    assert cap < -.62
    for normal in ((1, 1, -2), (1, 1, -1, -1)):
        for values in product(range(-2, 4), repeat=len(normal)):
            other = reflect(values, normal)
            if other is None:
                continue
            assert reflect(other, normal) == values
            assert sum(values) == sum(other) and square_norm(values) == square_norm(other)
            checked += 1
    assert reflect((0, 0, 0, 2), (1, 1, -1, -1)) == (1, 1, -1, 1)
    linear = np.asarray((.01, -.01, .02, -.02))
    factor = np.asarray(((1., -1., 0., 0.), (0., 0., .4, -.4)))
    lower, upper = np.asarray((-.1, -.4, -.7, -.7)), np.asarray((.4, .1, .7, .7))
    majorant, _, _ = joint_cell_upper(factor, linear, -.5, lower, upper, (2, 2), 2.)
    # The boundary can exceed .4 by spending the retained energy on both groups.
    # The independent enumeration below is the validity check for every point.
    assert majorant < 1.58
    for i, j in product(range(-7, 8), repeat=2):
        x = np.asarray((i, -i, j, -j))/10
        if np.all(x >= lower) and np.all(x <= upper) and x@x <= 1:
            ax = factor@x
            assert ax@ax + 2*linear@x - .5 <= majorant + 1e-10
            checked += 1
    return checked + 3


def geometry(matrix, signs, layout):
    columns = matrix.astype(np.float64) * signs
    centered = columns.copy()
    common = lcm(*layout.sizes)
    factors = tuple(common // size for size in layout.sizes)
    for group in layout.groups:
        centered[:, list(group)] -= columns[:, list(group)].mean(axis=1, keepdims=True)
    eig, rotation = np.linalg.eigh(centered @ centered.T)
    eig = np.maximum(0., eig[::-1])
    rotation = rotation[:, ::-1]
    count = min(max(HEADS), int(np.count_nonzero(eig > eig.max() * 1e-14)))
    axes = (rotation[:, :count].T @ centered) / np.sqrt(eig[:count, None])
    return eig, rotation, axes, columns, centered, common, factors


def evaluate(codes, raw, bits, y, error, matrices, signs, layout, spans, exponent, joint_divisor):
    eigen, rotation, axes, columns, centered, common, factors = matrices
    residual = (np.asarray(codes, dtype=object) - raw) * signs
    mean_lattice = np.zeros(len(residual), dtype=object)
    projected_energy = 0
    for group, factor in zip(layout.groups, factors, strict=True):
        total = sum(map(int, residual[list(group)]))
        mean_lattice[list(group)] = total * factor
        projected_energy += factor * total**2
    tail = common*square_norm(residual) - projected_energy
    assert tail >= 0
    energy = square_norm(y)
    if not energy:
        return []
    normal = np.sqrt(float(energy))
    scale = (1 << exponent) / normal
    center = rotation.T @ (columns @ mean_lattice.astype(np.float64)) * (scale/common)
    observed = rotation.T @ (y.astype(np.float64)/normal)
    widths = np.sqrt(eigen) * np.sqrt(float(tail)/common)*scale
    true = rotation.T @ (error.astype(np.float64)/normal)
    modes = {}
    peak_cells = None
    if len(axes) and tail:
        labels = layout.labels(len(residual))
        denominator = np.sqrt(float(tail)*common)
        exact_coordinate = axes @ ((residual * common - mean_lattice).astype(np.float64) / denominator)
        for feature, peak in (("cell", False), ("peak", True)):
            lo, hi = signed_cell(raw, codes, bits, spans, signs, peak)
            assert all(a <= e <= b for a, e, b in zip(lo, residual, hi, strict=True))
            lower = ((lo*common-mean_lattice).astype(np.float64)) / denominator
            upper = ((hi*common-mean_lattice).astype(np.float64)) / denominator
            if peak:
                peak_cells = lower, upper
            simple, joint = intervals(axes, lower, upper, layout.groups, labels)
            for name, enclosure in (("box", simple), ("joint", joint)):
                assert np.all(exact_coordinate >= enclosure[:, 0]-1e-9)
                assert np.all(exact_coordinate <= enclosure[:, 1]+1e-9)
                modes[f"{feature}-{name}"] = enclosure + np.asarray((-1e-12, 1e-12))
    rows = []
    for divisor in DIVISORS:
        # The existing oracle expects an ascending covariance diagonal.
        upper_base, lower_base = relative_risk((center[::-1], widths[::-1], observed[::-1]), divisor)
        true_risk = divisor**2*(true@true) - (observed-true)@(observed-true)
        assert true_risk <= upper_base + max(1., abs(true_risk)) * 1e-8
        compared = {f"{feature}-{name}-{head}": upper_base
                    for feature in ("cell", "peak") for name in ("box", "joint") for head in HEADS}
        for label, band in modes.items():
            for head in HEADS:
                upper = upper_risk(center, widths, observed, divisor, band[:head])
                assert true_risk <= upper + max(1., abs(true_risk)) * 1e-8
                compared[f"{label}-{head}"] = min(upper, upper_base)
        joint = None
        if joint_divisor == divisor and peak_cells is not None:
            order = [lane for group in layout.groups for lane in group]
            lower, upper = (edge[order] for edge in peak_cells)
            image = ((rotation.T @ centered[:, order]) * (np.sqrt(float(tail)/common) * scale))
            c = divisor**2-1
            linear = image.T @ (c*center+observed)
            constant = c*(center@center) + 2*(observed@center) - 1
            diagnostic, priced, steps = joint_cell_upper(np.sqrt(c)*image, linear, constant,
                                                         lower, upper, layout.sizes, c*widths[0]**2)
            assert true_risk <= diagnostic + max(1., abs(true_risk)) * 1e-8
            compared["joint-cells-dual"] = min(diagnostic, compared["peak-joint-8"])
            joint = dict(upper=diagnostic, priced_lanes=priced, improvements=steps)
        rows.append(dict(divisor=divisor, baseline=(upper_base, lower_base), bounds=compared, joint=joint,
                         spans={k: v.tolist() for k, v in modes.items()} if divisor == DIVISORS[0] else None))
    return rows


def assess(case, counters, root_signs, source_signs):
    static = case.exact_weights if case.exact_weights is not None else case.weights
    matrix, exponent, gram = prepare(static, allow_wide=static.shape[0] <= 4)
    width = matrix.shape[1]
    sizes = partition(case.scale_groups, width, 256)
    spans = positions(sizes)
    key = case.route, case.identity
    if case.domain == "gemm-fixed":
        signs = root_signs
    elif case.receiver == "horizontal":
        signs = source_signs.pop(key)
    else:
        signs = packet_signs(matrix, packet_gram(matrix, sizes), sizes)
        if case.domain == "sana":
            source_signs[key] = signs
    limits = compile_partitions(matrix.astype(np.float64)*signs, sizes, "bank-balanced", BUDGETS)
    shift = 1 << exponent
    bias = np.asarray(case.exact_bias or (0,)*matrix.shape[0], dtype=object)
    reference = exact_outputs(matrix, case.inputs)*shift + bias
    result = []
    for budget, layout in limits.items():
        matrices = geometry(matrix, signs, layout)
        for bits in FORMATS:
            codes = case.encode(bits)
            observed = exact_outputs(matrix, codes)*shift + bias
            for index, (y, r) in enumerate(zip(observed, reference, strict=True)):
                error = y-r
                numerator, denominator = square_norm(error), square_norm(r)
                joint_divisor = (16 if case.domain == "wan" else 64) if budget == 24 and bits == 8 else None
                details = evaluate(codes[index], case.inputs[index], bits, y, error, matrices, signs, layout,
                                   spans, exponent, joint_divisor)
                reflection = None
                if case.domain == "gemm-fixed" and bits == 8:
                    reflection = alternate(matrix, exponent, signs, layout, spans, case.inputs[index], codes[index],
                                           bits, y, 20261217 + index, rounds=12, axis=matrices[1][:, 0])
                    if reflection["candidate"] is not None:
                        reflection["encoded"] = codes[index]
                        reflection["original"] = case.inputs[index]
                        reflection["signs"] = signs.tolist()
                        reflection["groups"] = layout.groups
                        reflection["widths"] = sizes
                    result_key = f"{case.domain}/{case.route}/{case.receiver}/{budget}/8/64"
                    counters[f"{result_key}/reflection"] += int(reflection["candidate"] is not None)
                    strict = next(item for item in details if item["divisor"] == 64)
                    alternate_risk = reflection["risk"] / square_norm(y)
                    assert all(upper >= alternate_risk - 1e-8 for upper in strict["bounds"].values())
                for row in details:
                    divisor = row["divisor"]
                    truth = numerator*divisor**2 <= denominator
                    result_key = f"{case.domain}/{case.route}/{case.receiver}/{budget}/{bits}/{divisor}"
                    counters[f"{result_key}/cases"] += 1
                    counters[f"{result_key}/actual"] += int(truth)
                    baseline = row["baseline"][0] < -1e-9
                    assert not baseline or truth
                    counters[f"{result_key}/ellipsoid"] += int(baseline)
                    for label, value in row["bounds"].items():
                        accepted = value < -1e-9
                        assert not accepted or truth
                        counters[f"{result_key}/{label}"] += int(accepted)
                result.append(dict(budget=budget, bits=bits, row=index, error=numerator, signal=denominator,
                                   details=details, reflection=reflection))
    return dict(domain=case.domain, identity=case.identity, route=case.route, receiver=case.receiver,
                layouts={budget: layout.groups for budget, layout in limits.items()}, signs=signs.tolist(),
                records=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    checked = controls()
    root_signs, _ = frozen_pairs()
    counters, source_signs = Counter(), {}
    cases = [assess(case, counters, root_signs, source_signs) for case in fixtures()]
    assert len(cases) == 199 and not source_signs
    report = dict(controls=checked, cases=cases, counters=counters, numpy=np.__version__)
    payload = json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"{checked} cell controls and {len(cases)} learned geometry cases", flush=True)


if __name__ == "__main__":
    main()
