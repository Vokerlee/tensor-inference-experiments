"""Exact angular envelope and a reference-dependent tail witness."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

PARENT = Path(__file__).resolve().parents[1] / "2026-12-18-rms-conditional-pilot-cut"


def load():
    spec = importlib.util.spec_from_file_location("conditional", PARENT / "replay.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = PARENT / "evidence.zip"
    assert sha256(path.read_bytes()).hexdigest() == "e5ed4aa0fd1f75a34a2b65cee4d1db86e8468898d895053d7ba9702b2d27c99c"
    with ZipFile(path) as evidence:
        return module, json.loads(gzip.decompress(evidence.read("report.json.gz")))


def setup(model, conditional, kernel, order, count):
    prepared = conditional.prepare(model, kernel, order, count)
    denominator = prepared["denominator"]
    tail = prepared["tail"]
    cross = [[kernel[i][j] for j in order[:count]] for i in tail]
    shifted = [[denominator * kernel[i][j] - model.dot(x, y)
                for j, y in zip(tail, cross, strict=True)]
               for i, x in zip(tail, prepared["lift"], strict=True)]
    return dict(prepared=prepared, shifted=shifted, square=model.gram(shifted))


def angular(model, item, reference, total):
    prepared = item["prepared"]
    gram, square = item["shifted"], item["square"]
    t = [reference[index] for index in prepared["tail"]]
    image = [model.dot(row, t) for row in gram]
    second_image = [model.dot(row, t) for row in square]
    weighted = model.dot(t, image)
    denom = total * prepared["denominator"]
    row_first = row_second = 0
    for i, (row, row2) in enumerate(zip(gram, square, strict=True)):
        row_first = max(row_first, sum(abs(total * x - image[i] * u)
                                       for x, u in zip(row, t, strict=True)))
        row_second = max(row_second, sum(
            abs(total**2 * x - total * (second_image[i] * u + image[i] * v)
                + image[i] * weighted * u)
            for x, u, v in zip(row2, t, image, strict=True)))
    bound = min(Fraction(prepared["tail_cap"], prepared["denominator"]),
                Fraction(row_first, denom), Fraction(model.ceil_root(row_second), denom))

    # Power iteration in the metric induced by G, using integers only.
    pivot = max(range(len(t)), key=lambda index: gram[index][index])
    coeff = [int(i == pivot) for i in range(len(t))]
    for _ in range(6):
        result = [model.dot(row, coeff) for row in gram]
        radial = model.dot(t, result)
        next_coeff = [total * v - radial * u for v, u in zip(result, t, strict=True)]
        maximum = max(map(abs, next_coeff))
        if maximum == 0:
            break
        shift = max(0, maximum.bit_length() - 80)
        coeff = [(1 if v >= 0 else -1) * (abs(v) >> shift) for v in next_coeff]
    direction = [Fraction(model.dot(row, coeff), prepared["denominator"]) for row in gram]
    direction_energy = model.dot(coeff, direction)
    assert direction_energy > 0
    return bound, Fraction(weighted, prepared["denominator"]), dict(
        prepared, direction=direction, direction_energy=direction_energy,
    )


def estimate(model, conditional, reference, total, order, p, remaining, preparation, bound, radial):
    center = [Fraction(0)] * len(reference)
    for index, value in zip(order[:len(p)], p, strict=True):
        center[index] = Fraction(value)
    for index, row in zip(preparation["tail"], preparation["lift"], strict=True):
        center[index] = Fraction(model.dot(row, p), preparation["denominator"])
    radial_center = model.dot(reference, center)
    transverse_center = model.dot(center, center) - radial_center**2 / total
    assert transverse_center >= 0
    longitudinal_low = total + radial_center - conditional.root_interval(remaining * radial)[1]
    tangent_hi = conditional.root_interval(transverse_center)[1] + conditional.root_interval(remaining * bound)[1]
    return longitudinal_low, total * tangent_hi**2


def sufficient(longitudinal, tangent, energy, total, divisor):
    cos_threshold = 1 - Fraction(energy, 2 * total * divisor**2)
    return longitudinal > 0 and (1 - cos_threshold**2) * longitudinal**2 >= cos_threshold**2 * tangent


def experiment(model, conditional, frozen, previous, matrix, sources, bias, epsilon):
    kernel = model.gram(matrix)
    order = frozen["order"]
    cases = {count: setup(model, conditional, kernel, order, count) for count in conditional.COUNTS}
    sums = {}
    evidence = []
    for source, row, prior in zip(sources, frozen["rows"], previous["rows"], strict=True):
        y = [model.dot(weight, source) + offset for weight, offset in zip(matrix, bias, strict=True)]
        energy = model.dot(y, y)
        assert energy == row["energy"]
        total = energy + epsilon
        records = {}
        for count, item in cases.items():
            bound, radial, prepared = angular(model, item, y, total)
            for bits in model.BITS:
                mode = row["modes"][str(bits)]
                _, _, coarse, earlier_failure = prior[f"{count}/{bits}"]
                delta = model.encoded(source, bits)
                p = tuple(model.dot(matrix[i], delta) for i in order[:count])
                _, remaining = conditional.upper(model, p, model.dot(delta, delta), prepared)
                longitudinal, tangent = estimate(model, conditional, y, total, order, p, remaining,
                                                 prepared, bound, radial)
                witness = conditional.witnesses(model, y, epsilon, order, p, remaining, prepared)
                for divisor in model.TOLERANCES:
                    key = f"{divisor}/{count}/{bits}"
                    old = model.sufficient(energy, coarse, divisor)
                    new = sufficient(longitudinal, tangent, energy, total, divisor)
                    exact = mode["exact"][str(divisor)]
                    assert not new or exact
                    assert not (witness[divisor] and (old or new))
                    assert not (earlier_failure[str(divisor)] and new)
                    tally = sums.setdefault(key, Counter())
                    tally["exact"] += exact
                    tally["conditional"] += old
                    tally["angular"] += new
                    tally["either"] += old or new
                    tally["angular_ambiguity"] += exact and witness[divisor]
                    records[key] = (old, new, witness[divisor])
        evidence.append(records)
    return dict(summary=sums, rows=evidence)


def controls(model, conditional):
    matrix = [[1, 0], [0, 3]]
    kernel = model.gram(matrix)
    item = setup(model, conditional, kernel, (0, 1), 1)
    bound, radial, _ = angular(model, item, [0, 100], 10000)
    assert bound == 0 and radial == 90000
    known_parallel = estimate(model, conditional, [0, 100], 10000, (0, 1), (0,),
                              Fraction(2), item["prepared"], bound, radial)
    assert sufficient(*known_parallel, 10000, 10000, 128)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    conditional, previous = load()
    model, frozen = conditional.parent()
    controls(model, conditional)
    matrix, sources, bias, epsilon, _ = model.captured(json.loads(model.PROTOCOL.read_text()))
    outcomes = experiment(model, conditional, frozen, previous, matrix, sources, bias, epsilon)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    data = json.dumps(outcomes, separators=(",", ":"), sort_keys=True).encode()
    args.output.write_bytes(gzip.compress(data, mtime=0))
    print("ANGULAR", json.dumps(outcomes["summary"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
