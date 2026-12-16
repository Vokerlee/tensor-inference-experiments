"""Evaluate conditioned normalization guards on the frozen receiver frontier."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import zipfile

from captured_scale_receiver_frontier import dot, encode
from partial_gram_contrast import binary, decoded, integer_units
from probe_partial_gram_contrast import inputs


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/captured-operator-receiver-cut-20261216/protocol.json"


def gram_rows(matrix):
    result = [[0] * len(matrix) for _ in matrix]
    for i, row in enumerate(matrix):
        for j in range(i, len(matrix)):
            value = abs(dot(row, matrix[j]))
            result[i][j] = value
            result[j][i] = value
    return result


def prepare(weight):
    row_gram = gram_rows(weight)
    row_energy = tuple(row[i] for i, row in enumerate(row_gram))
    row_sum = max(map(sum, row_gram))
    p = tuple(1 for _ in weight)
    candidates = [F(row_sum)]
    for _ in range(3):
        p = tuple(max(1, dot(row, p)) for row in row_gram)
        candidates.append(max(F(dot(row, p), score) for row, score in zip(row_gram, p, strict=True)))
    diagonal = tuple(map(sum, gram_rows(tuple(zip(*weight)))))
    probes = sorted(range(len(weight)), key=lambda index: (-row_energy[index], index))[:4]
    return {"frobenius": F(sum(row_energy)), "row-sum": F(row_sum), "weighted-row-sum": min(candidates)}, diagonal, probes


def guard(moments, norm2, bound, eps, cosines2):
    x2, q2, cross = moments
    if min(x2, q2, cross, norm2) <= 0 or norm2 < eps * eps:
        return {"clamp": False, "accept": [False for _ in cosines2]}
    residual2 = x2 - cross * cross / q2
    axial2 = residual2 * (bound - norm2 / q2)
    assert residual2 >= 0 and axial2 >= 0
    center2 = cross * cross * norm2 / (q2 * q2)
    delta = center2 - axial2 - eps * eps
    clamp = delta >= 0 and delta * delta >= 4 * axial2 * eps * eps
    count = [clamp and bound * (x2 * q2 - cross * cross) <= (1 - cosine2) * x2 * norm2 for cosine2 in cosines2]
    return {"clamp": clamp, "accept": count}


def weighted_moments(source, code, diagonal):
    return tuple(sum(w * a * b for w, a, b in zip(diagonal, left, right, strict=True))
                 for left, right in ((source, source), (code, code), (source, code)))


def source_code(source, size, name, mode):
    code = []
    for first in range(0, len(source), size):
        _, stored, encoded = encode(source[first:first + size], name, mode)
        code.extend(value * stored / 2 for value in encoded)
    return tuple(code)


def square(vector):
    return dot(vector, vector)


def geometry(witness):
    weight = [tuple(map(F, row)) for row in witness["weight"]]
    source, code = (tuple(map(F, witness[field])) for field in ("source", "code"))
    norm2 = square(tuple(dot(row, code) for row in weight))
    result = guard((square(source), square(code), dot(source, code)), norm2, F(witness["bound"]),
                   F(witness["eps"]), (F(witness["cosine2"]),))
    return {"id": witness["id"], **result}


def parent_cases(protocol):
    path = ROOT / protocol["parent_evidence"]
    assert sha256(path.read_bytes()).hexdigest() == protocol["parent_sha256"]
    records = {}
    with zipfile.ZipFile(path) as archive:
        with archive.open("cases.jsonl") as stream:
            for line in stream:
                row = json.loads(line)
                key = tuple(row[field] for field in ("layer", "spatial_index", "group_size", "format", "mode"))
                assert key not in records
                records[key] = row
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text())
    parent = parent_cases(protocol)
    cosine2 = tuple(F(value)**2 for value in protocol["cosines"])
    eps = F(protocol["epsilon"])
    args.output.mkdir(parents=True, exist_ok=True)
    records, layers = [], []
    for layer, matrix, sources, indices in inputs(ROOT):
        weight_ints, exponent = integer_units(decoded(word) for row in matrix for word in row)
        width = len(sources[0])
        weight = tuple(weight_ints[i:i + width] for i in range(0, len(weight_ints), width))
        bounds, diagonal, probes = prepare(weight)
        unit = binary(exponent)
        diagonal = tuple(value * unit**2 for value in diagonal)
        bounds = {name: value * unit**2 for name, value in bounds.items()}
        layers.append({"layer": layer, "bounds": {name: str(value) for name, value in bounds.items()},
                       "diagonal": [str(value) for value in diagonal], "probe_rows": probes})
        for source_words, index in zip(sources, indices, strict=True):
            source = tuple(map(decoded, source_words))
            for key, row in parent.items():
                if key[:2] != (layer, index):
                    continue
                code = source_code(source, *key[2:])
                observed = F(row["decoded2"])
                plain = (square(source), square(code), dot(source, code))
                weighted = weighted_moments(source, code, diagonal)
                selected = [(dot(weight[i], code) * unit)**2 for i in probes]
                late = {name: guard(plain, observed, bound, eps, cosine2) for name, bound in bounds.items()}
                late["diagonal"] = guard(weighted, observed, F(1), eps, cosine2)
                early = {name: guard(plain, lower, bounds["weighted-row-sum"], eps, cosine2)
                         for name, lower in (("one-row", selected[0]), ("four-rows", max(selected)))}
                records.append({"key": key, "plain": list(map(str, plain)), "weighted": list(map(str, weighted)),
                                "observed2": str(observed), "probe_values2": list(map(str, selected)),
                                "late": late, "early": early})
    assert len(records) == len(parent) == 96
    result = {"layers": layers, "cases": records, "geometry": [geometry(case) for case in protocol["geometry_witnesses"]]}
    (args.output / "cases.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
