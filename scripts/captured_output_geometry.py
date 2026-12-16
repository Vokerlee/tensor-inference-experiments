"""Use prepared output geometry and preserve legal same-weight receiver collisions."""

import argparse
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
import json
from math import lcm
from pathlib import Path
import zipfile

from captured_operator_receiver_cut import source_code
from captured_panel_receiver_support import archive_cases, orthogonal
from captured_scale_receiver_frontier import dot, root_bound
from partial_gram_contrast import binary, decoded, integer_units
from probe_partial_gram_contrast import inputs


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/captured-output-geometry-20261216/protocol.json"
EPS = F(1, 65536)


def multiply(rows, unit, vector):
    denominator = lcm(*(value.denominator for value in vector))
    integers = [int(value * denominator) for value in vector]
    return tuple(dot(row, integers) * unit / denominator for row in rows)


def prepare(weights, unit):
    gram = [[0] * len(weights) for _ in weights]
    for i, row in enumerate(weights):
        for j in range(i, len(weights)):
            gram[i][j] = gram[j][i] = dot(row, weights[j])
    unit2 = unit * unit
    diagonal = [sum(map(abs, row)) * unit2 for row in gram]
    return {"weights": weights, "unit": unit, "gram": gram, "unit2": unit2, "diag": diagonal,
            "bound": max(diagonal), "trace": sum(gram[i][i] for i in range(len(gram))) * unit2,
            "gram_f2": sum(dot(row, row) for row in gram) * unit2**2}


def panel(bank, source, code):
    q2 = dot(code, code)
    j = dot(source, code)
    alpha = j / q2 if q2 else F(0)
    u = multiply(bank["weights"], bank["unit"], code)
    return {"bank": bank, "u": u, "q2": q2, "u2": dot(u, u), "alpha": alpha,
            "r2": dot(source, source) - alpha * j}


def h_apply(tile, direction, mode):
    bank = tile["bank"]
    if mode == "dense":
        gram_v = multiply(bank["gram"], bank["unit2"], direction)
    else:
        gram_v = tuple(a * b for a, b in zip(bank["diag"], direction, strict=True))
    scale = dot(tile["u"], direction) / tile["q2"] if tile["q2"] else F(0)
    return tuple(v - scale * u for v, u in zip(gram_v, tile["u"], strict=True))


def perpendicular_cap(tile, z, s2, h_z, axial2, mode):
    bank = tile["bank"]
    trace_cut = tile["u2"] / tile["q2"] if tile["q2"] else F(0)
    if mode == "dense":
        gu = multiply(bank["gram"], bank["unit2"], tile["u"])
        f2 = bank["gram_f2"] + trace_cut**2
        if tile["q2"]:
            f2 -= 2 * dot(tile["u"], gu) / tile["q2"]
        projected = f2 - 2 * dot(h_z, h_z) / s2 + (axial2 / s2)**2
        return min(bank["bound"], bank["trace"] - trace_cut - axial2 / s2, root_bound(projected, True))
    diagonal = bank["diag"]
    largest, second = sorted(diagonal, reverse=True)[:2]
    index = diagonal.index(largest)
    direct = second + (largest - second) * (1 - z[index]**2 / s2)
    return min(direct, sum(diagonal) - trace_cut - axial2 / s2)


def passes(output, z, s2, cosine):
    norm2 = dot(output, output)
    inner = dot(output, z)
    if norm2 < EPS**2:
        target = 1 + norm2 / EPS**2 - 2 * (1 - cosine)
        assert target > 0
        return inner >= 0 and 4 * inner**2 >= target**2 * EPS**2 * s2
    return inner >= 0 and inner**2 >= cosine**2 * norm2 * s2


def transverse_candidates(vectors, z, s2):
    for index, vector in enumerate(vectors):
        transverse = orthogonal(vector, z, s2)
        length2 = dot(transverse, transverse)
        if not length2:
            continue
        radius = root_bound(s2 / length2, False)
        for sign in (-1, 1):
            yield index, sign, tuple(sign * radius * x for x in transverse)


def adverse(tiles, center, z, s2, cosine, tau, candidates, axial_images):
    for (index, sign, transverse), images in candidates:
        direction = tuple(v - tau * axis for v, axis in zip(transverse, z, strict=True))
        output = list(center)
        factors = []
        for tile, lateral, axial in zip(tiles, images, axial_images, strict=True):
            image = tuple(v - tau * x for v, x in zip(lateral, axial, strict=True))
            power = dot(direction, image)
            factor = root_bound(tile["r2"] / power, False) if power else F(0)
            factors.append(factor)
            for position, term in enumerate(image):
                output[position] += factor * term
        if not passes(output, z, s2, cosine):
            return {"direction": index, "sign": sign, "factors": list(map(str, factors))}
    return None


def evaluate_geometry(tiles, z, s2, thresholds, mode):
    center = tuple(sum(tile["alpha"] * value for tile, value in zip(tiles, group, strict=True))
                   for group in zip(*(tile["u"] for tile in tiles)))
    central = dot(center, z)
    side = root_bound(s2 * dot(center, center) - central**2, True)
    minimum = central
    precomputed = []
    axial_images = []
    for tile in tiles:
        hz = h_apply(tile, z, mode)
        axial2 = dot(z, hz)
        minimum -= root_bound(tile["r2"] * axial2, True)
        cross = root_bound(s2 * dot(hz, hz) - axial2**2, True)
        cap = perpendicular_cap(tile, z, s2, hz, axial2, mode)
        precomputed.append((tile["r2"], axial2, cross, cap))
        axial_images.append(hz)
    clamp = minimum >= EPS * root_bound(s2, True)
    result = []
    candidates = None
    for cosine, tau in thresholds:
        upper = side - tau * central
        for r2, axial2, cross, cap in precomputed:
            upper += root_bound(r2 * (s2 * cap + 2 * tau * cross + tau**2 * axial2), True)
        accepted = clamp and upper <= 0
        record = {"bound": str(upper), "accept": accepted}
        if mode == "dense":
            if not accepted and candidates is None:
                candidates = [(candidate, [h_apply(tile, candidate[2], "dense") for tile in tiles])
                              for candidate in transverse_candidates([center] + [tile["u"] for tile in tiles], z, s2)]
            record["adverse"] = None if accepted else adverse(tiles, center, z, s2, cosine, tau, candidates, axial_images)
        result.append(record)
    return {"axial": str(minimum), "clamp": clamp, "decisions": result}


def ordered_cells(source, q, size, scores):
    permutation = list(range(len(source)))
    for start in range(0, len(source), size):
        cells = defaultdict(list)
        for index in range(start, start + size):
            cells[q[index]].append(index)
        for cell in cells.values():
            destinations = sorted(cell, key=lambda i: (scores[i], i))
            origins = sorted(cell, key=lambda i: (source[i], i))
            for destination, origin in zip(destinations, origins, strict=True):
                permutation[destination] = origin
    return permutation


def legal_swaps(weight, unit, source, q, size, z, s2, thresholds, labels):
    raw = multiply(weight, unit, source)
    first = (F(1),) + (F(0),) * (len(z) - 1)
    last = (F(0),) * (len(z) - 1) + (F(1),)
    columns = tuple(zip(*weight))
    axial = multiply(columns, unit, z)
    candidates = [(index, sign, multiply(columns, unit, vector))
                  for index, sign, vector in transverse_candidates([raw, first, last], z, s2)]
    result = []
    for (cosine, tau), label in zip(thresholds, labels, strict=True):
        candidate = None
        if label:
            for index, sign, lateral in candidates:
                scores = tuple(v - tau * x for v, x in zip(lateral, axial, strict=True))
                order = ordered_cells(source, q, size, scores)
                alternate = tuple(source[i] for i in order)
                if dot(scores, alternate) <= 0:
                    continue
                output = multiply(weight, unit, alternate)
                if not passes(output, z, s2, cosine):
                    candidate = {"direction": index, "sign": sign, "order": order,
                                 "normalized_input2": str(dot(output, output)), "inner": str(dot(output, z))}
                    break
        result.append(candidate)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text())
    labels = archive_cases(protocol, "label")
    parents = {}
    path = ROOT / protocol["parent_archive"]
    assert sha256(path.read_bytes()).hexdigest() == protocol["parent_sha256"]
    with zipfile.ZipFile(path) as old:
        parents = {tuple(row["key"]): row for row in map(json.loads, old.read("cases.jsonl").splitlines())}
    thresholds = tuple(tuple(map(F, pair)) for pair in protocol["cosines_and_tangents"])
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "cases.jsonl").open("x") as output:
        for layer, matrix, sources, indices in inputs(ROOT):
            integers, exponent = integer_units(decoded(word) for row in matrix for word in row)
            unit = binary(exponent)
            width = len(sources[0])
            weight = tuple(integers[i:i + width] for i in range(0, len(integers), width))
            plans = {size: [prepare(tuple(row[first:first + size] for row in weight), unit)
                            for first in range(0, width, size)] for size in (128, 256)}
            for words, spatial in zip(sources, indices):
                source = tuple(map(decoded, words))
                for key, label in labels.items():
                    if key[:2] != (layer, spatial):
                        continue
                    q = source_code(source, *key[2:])
                    z = multiply(weight, unit, q)
                    s2 = dot(z, z)
                    assert s2 == F(label["decoded2"]) and key in parents
                    views = {}
                    for size, banks in plans.items():
                        tiles = [panel(bank, source[first:first + size], q[first:first + size])
                                 for first, bank in zip(range(0, width, size), banks, strict=True)]
                        views[str(size)] = {mode: evaluate_geometry(tiles, z, s2, thresholds, mode)
                                            for mode in ("dense", "diagonal")}
                    swaps = legal_swaps(weight, unit, source, q, key[2], z, s2, thresholds, label["labels"]["full"]["accept"])
                    output.write(json.dumps({"key": key, "views": views, "swaps": swaps}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
