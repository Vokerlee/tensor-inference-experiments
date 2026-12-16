"""Certify a low-bit product after acquiring selected exact source readouts."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import zipfile

from captured_operator_receiver_cut import source_code
from captured_scale_receiver_frontier import dot, root_bound
from partial_gram_contrast import binary, decoded, integer_units, nearest_integer
from probe_partial_gram_contrast import inputs


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/captured-receiver-row-observations-20261216/protocol.json"


def archive(protocol, family):
    raw = (ROOT / protocol[family + "_archive"]).read_bytes()
    assert sha256(raw).hexdigest() == protocol[family + "_sha256"]
    with zipfile.ZipFile(ROOT / protocol[family + "_archive"]) as book:
        rows = [json.loads(line) for line in book.read("cases.jsonl").splitlines()]
    if family == "collision":
        return {tuple(row["key"]): row for row in rows}
    fields = ("layer", "spatial_index", "group_size", "format", "mode")
    return {tuple(row[field] for field in fields): row for row in rows}


def prepare(weight, unit, counts):
    # Fraction-free Schur updates. The active block divided by previous
    # is the exact current output Gram in units of unit**2.
    n = len(weight)
    matrix = [[0] * n for _ in range(n)]
    for i, row in enumerate(weight):
        for j in range(i, n):
            matrix[i][j] = matrix[j][i] = dot(row, weight[j])
    active = list(range(n))
    previous = 1
    steps = []
    states = {}
    for count in range(max(counts) + 1):
        if count in counts:
            packed = [(i, tuple(matrix[i][j] for j in active)) for i in active]
            scale = unit**2 / previous
            trace = scale * sum(matrix[i][i] for i in active)
            row_bound = scale * max(sum(abs(x) for x in row) for _, row in packed)
            states[count] = (tuple(active), packed, scale, trace, row_bound)
        if count == max(counts):
            break
        index = max(active, key=lambda i: (matrix[i][i], -i))
        pivot = matrix[index][index]
        assert pivot > 0
        active.remove(index)
        vector = {i: matrix[i][index] for i in active}
        steps.append((index, pivot * unit**2 / previous, {i: F(value, pivot) for i, value in vector.items()}))
        for offset, i in enumerate(active):
            for j in active[offset:]:
                quotient, remainder = divmod(pivot * matrix[i][j] - vector[i] * vector[j], previous)
                assert not remainder
                matrix[i][j] = matrix[j][i] = quotient
        previous = pivot
    return steps, states


def scaled_product(weight, unit, source):
    values, se = integer_units(source)
    return tuple(dot(row, values) * unit * binary(se) for row in weight)


def active_action(state, vector):
    active, rows, unit, _, _ = state
    values, exponent = integer_units(vector[i] for i in active)
    result = [F(0)] * len(vector)
    for index, row in rows:
        result[index] = dot(row, values) * unit * binary(exponent)
    return result


def certify(state, moments, predicted, residual_q, z, thresholds, eps):
    x2, q2, cross = moments
    s2 = dot(z, z)
    alpha = cross / q2 if q2 else F(0)
    energy = x2 - alpha * cross
    center = tuple(a + alpha * v for a, v in zip(predicted, residual_q, strict=True))
    axial = dot(z, center)
    side = root_bound(s2 * dot(center, center) - axial**2, True)
    hz = active_action(state, z)
    trace = state[3]
    if q2:
        correction = dot(residual_q, z) / q2
        hz = tuple(h - correction * v for h, v in zip(hz, residual_q, strict=True))
        trace -= dot(residual_q, residual_q) / q2
    radius_axis = dot(z, hz)
    cross_term = root_bound(s2 * dot(hz, hz) - radius_axis**2, True)
    perpendicular = min(trace - radius_axis / s2, state[4])
    assert min(perpendicular, radius_axis, energy) >= 0
    minimum = axial - root_bound(energy * radius_axis, True)
    clamp = s2 >= eps**2 and minimum >= eps * root_bound(s2, True)
    cone = [side - tau * axial + root_bound(energy * (perpendicular * s2 + 2 * tau * cross_term + tau**2 * radius_axis), True)
            for tau in thresholds]
    return {"axial": str(minimum), "clamp": clamp, "cone": list(map(str, cone)),
            "accept": [clamp and bound <= 0 for bound in cone]}


def interpolate(source, candidate, weight, unit, steps, states, taus, eps):
    z = scaled_product(weight, unit, candidate)
    exact = scaled_product(tuple(weight[index] for index, _, _ in steps), unit, source)
    full_x = dot(source, source)
    full_q = dot(candidate, candidate)
    full_cross = dot(source, candidate)
    x_prediction, q_prediction = [F(0)] * len(z), [F(0)] * len(z)
    records = []
    for count in range(len(steps) + 1):
        if count in states:
            residual_q = [a - b for a, b in zip(z, q_prediction, strict=True)]
            result = certify(states[count], (full_x, full_q, full_cross), x_prediction, residual_q, z, taus, eps)
            result.update(count=count, moments=list(map(str, (full_x, full_q, full_cross))))
            records.append(result)
        if count == len(steps):
            break
        index, variance, direction = steps[count]
        dx, dq = exact[count] - x_prediction[index], z[index] - q_prediction[index]
        full_x -= dx * dx / variance
        full_q -= dq * dq / variance
        full_cross -= dx * dq / variance
        for lane, slope in direction.items():
            x_prediction[lane] += slope * dx
            q_prediction[lane] += slope * dq
        x_prediction[index], q_prediction[index] = exact[count], z[index]
    return exact, z, records


def collision_distinctions(witnesses, weight, unit, source, steps, exact):
    selected = tuple(weight[index] for index, _, _ in steps)
    outcomes = []
    for witness in witnesses:
        if witness is None:
            outcomes.append(None)
            continue
        changed = tuple(source[index] for index in witness["order"])
        alternative = scaled_product(selected, unit, changed)
        exact_index = next((i + 1 for i, (a, b) in enumerate(zip(exact, alternative)) if a != b), None)
        rounded_index = next((i + 1 for i, (a, b) in enumerate(zip(exact, alternative))
                              if nearest_integer(16 * a) != nearest_integer(16 * b)), None)
        outcomes.append({"exact": exact_index, "bin-1/16": rounded_index})
    return outcomes


def read_parent(protocol, prefix):
    path = ROOT / protocol[prefix + "_archive"]
    assert sha256(path.read_bytes()).hexdigest() == protocol[prefix + "_sha256"]
    with zipfile.ZipFile(path) as archive:
        rows = [json.loads(line) for line in archive.read("cases.jsonl").splitlines()]
    if prefix == "collision":
        return {tuple(row["key"]): row for row in rows}
    fields = ("layer", "spatial_index", "group_size", "format", "mode")
    return {tuple(row[field] for field in fields): row for row in rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text())
    labels = read_parent(protocol, "label")
    collisions = read_parent(protocol, "collision")
    taus = tuple(F(tau) for _, tau in protocol["cosines_and_tangents"])
    eps = F(protocol["epsilon"])
    args.output.mkdir(parents=True, exist_ok=True)
    for layer, matrix, sources, indices in inputs(ROOT):
        width = len(sources[0])
        integers, exponent = integer_units(decoded(word) for row in matrix for word in row)
        weight = tuple(integers[i:i + width] for i in range(0, len(integers), width))
        unit = binary(exponent)
        steps, states = prepare(weight, unit, protocol["query_counts"])
        records = []
        for values, spatial in zip(sources, indices, strict=True):
            source = tuple(map(decoded, values))
            for key, label in labels.items():
                if key[:2] != (layer, spatial):
                    continue
                code = source_code(source, *key[2:])
                exact, z, certificate = interpolate(source, code, weight, unit, steps, states, taus, eps)
                assert dot(z, z) == F(label["decoded2"])
                distinctions = collision_distinctions(collisions[key]["swaps"], weight, unit, source, steps, exact)
                records.append({"key": key, "observed": list(map(str, exact)), "certificates": certificate,
                                "distinctions": distinctions})
        report = {"layer": layer, "row_order": [step[0] for step in steps],
                  "pivot_variance": [str(step[1]) for step in steps], "records": records}
        name = layer.replace(".", "-") + ".json"
        (args.output / name).write_text(json.dumps(report, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
