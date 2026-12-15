"""Evaluate exact source and transform rounding on a matched convolution tile."""

import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/lowbit-convolution-vector-contract-20261216/protocol.json"
BT = ((1, 0, -1, 0), (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, 0, -1))
AT = ((1, 1, 1, 0), (0, 1, -1, -1))
HALF = Fraction(1, 2)
G = ((1, 0, 0), (HALF, HALF, HALF), (HALF, -HALF, HALF), (0, 0, 1))
MAGNITUDES = {
    "symmetric-int4": tuple(range(8)),
    "e2m1": (0, HALF, 1, 3 * HALF, 2, 3, 4, 6),
}


def transform(left, tile):
    partial = tuple(tuple(sum(a * b for a, b in zip(row, column)) for column in zip(*tile)) for row in left)
    return tuple(tuple(sum(a * b for a, b in zip(row, basis)) for basis in left) for row in partial)


def quantize(tile, name, scale):
    levels = MAGNITUDES[name]
    output = []
    for row in tile:
        codes = []
        for value in row:
            code = min(range(len(levels)), key=lambda index: (abs(abs(value) - scale * levels[index]), index % 2))
            codes.append((-1 if value < 0 else 1) * scale * levels[code])
        output.append(tuple(codes))
    return tuple(output)


def im2col(tile, filter_tile):
    weights = tuple(value for row in filter_tile for value in row)
    outputs = []
    for out_y, out_x in product(range(2), repeat=2):
        window = tuple(tile[out_y + y][out_x + x] for y, x in product(range(3), repeat=2))
        outputs.append(sum(value * weight for value, weight in zip(window, weights)))
    return tuple(outputs)


def winograd(operand, filter_tile):
    transformed_weights = transform(G, filter_tile)
    intermediate = tuple(tuple(a * b for a, b in zip(row, weights))
                         for row, weights in zip(operand, transformed_weights))
    return tuple(value for row in transform(AT, intermediate) for value in row)


def sse(reference, alternative):
    return sum((a - b) ** 2 for a, b in zip(reference, alternative))


def activation(values, bias):
    return tuple(max(0, value + bias) for value in values)


def evaluate(row, horizontal, vertical, name):
    lam, mu = Fraction(horizontal), Fraction(vertical)
    tile = (row,) * 4
    weights = tuple(tuple(a * b for b in (lam, 1, lam)) for a in (mu, 1, mu))
    reference = im2col(tile, weights)
    source_quantized = quantize(tile, name, 1)
    transform_quantized = quantize(transform(BT, tile), name, 2)
    lowered = {
        "im2col": im2col(source_quantized, weights),
        "winograd": winograd(transform_quantized, weights),
    }
    threshold = -reference[1]
    losses = {
        path: {
            "pre": str(sse(reference, result)),
            "threshold": str(sse(activation(reference, threshold), activation(result, threshold))),
            "active": str(sse(activation(reference, 1), activation(result, 1))),
        }
        for path, result in lowered.items()
    }
    return {
        "lambda": horizontal,
        "mu": vertical,
        "format": name,
        "transformed_activation": [[str(value) for value in row] for row in transform_quantized],
        "reference": [str(value) for value in reference],
        "outputs": {path: [str(value) for value in values] for path, values in lowered.items()},
        "common_source": [str(value) for value in winograd(transform(BT, source_quantized), weights)],
        "sse": losses,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    source = tuple(Fraction(value) for value in protocol["source_row"])
    with (args.output / "cases.jsonl").open("x") as output:
        for horizontal, vertical, name in product(protocol["lambda"], protocol["mu"], protocol["formats"]):
            output.write(json.dumps(evaluate(source, horizontal, vertical, name), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
