"""Exact rank and representability checks for a contiguous Winograd cohort."""

import argparse
import hashlib
import itertools
import json
from math import gcd
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/winograd-overlap-cut-20261216/protocol.json"
DIGEST = "dd36201a6d30317af344f9ea0b6f5d31f21d17cc13b2c4fec6a88f511fec8e21"
INPUT = ((1, 0, -1, 0), (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, 0, -1))
WEIGHT_X2 = ((2, 0, 0), (1, 1, 1), (1, -1, 1), (0, 0, 2))
OUTPUT = ((1, 1, 1, 0), (0, 1, -1, -1))
CORNERS = (((1, 0, 0), (0, 0, 0), (0, 0, 0)), ((0, 0, 0), (0, 0, 0), (0, 0, 1)))


def load_protocol():
    data = PROTOCOL.read_bytes()
    assert hashlib.sha256(data).hexdigest() == DIGEST
    return json.loads(data)


def bilinear(left, patch, right):
    return sum(a * b * patch[i][j] for i, a in enumerate(left) for j, b in enumerate(right))


def positions(height, width):
    return itertools.product(range(height), range(width))


def stencil_rows(filters, output_shape, source_width, stride):
    for i, j in positions(*output_shape):
        yield {
            (channel, (stride * i + a) * source_width + stride * j + b): value
            for channel, kernel in enumerate(filters)
            for a, row in enumerate(kernel)
            for b, value in enumerate(row)
            if value
        }


def primitive(row):
    factor = gcd(*row.values())
    if factor <= 1:
        return row
    return {col: value // factor for col, value in row.items()}


def exact_rank(rows):
    basis = {}
    for row in rows:
        while row:
            col = min(row)
            pivot = row[col]
            old = basis.get(col)
            if old is None:
                basis[col] = primitive(row)
                break
            common = gcd(old[col], pivot)
            a = old[col] // common
            b = pivot // common
            row = primitive({key: value for key in row.keys() | old.keys()
                             if (value := a * row.get(key, 0) - b * old.get(key, 0))})
    return len(basis)


def rank_case(shape, plane, model, axis):
    h, w = shape
    p, q = plane
    kernels = (tuple(tuple(a * b for b in axis) for a in axis),) if model == "separable-one" else CORNERS
    suffix_kernels = []
    for kernel in kernels:
        scale = bilinear(WEIGHT_X2[p], kernel, WEIGHT_X2[q])
        suffix_kernels.append(tuple(tuple(scale * a * b for b in INPUT[q]) for a in INPUT[p]))
    direct = list(stencil_rows(kernels, (2*h, 2*w), 2*w + 2, 1))
    suffix = list(stencil_rows(suffix_kernels, shape, 2*w + 2, 2))
    counts = [exact_rank(rows) for rows in (direct, suffix, direct + suffix)]
    return {"shape": shape, "plane": plane, "model": model, "ranks": counts, "state_rank": counts[2] - counts[1]}


def source_cases(shape, size):
    h, w = shape
    area = 4*h*w
    for p in range(area):
        for value in range(1, size):
            yield [value if i == p else 0 for i in range(area)]
    yield [(size - 1) if (i+j) % 2 else 0 for i, j in positions(2*h, 2*w)]
    yield [size - 1] * area
    if shape == [1, 1] and size == 2:
        yield from map(list, itertools.product(range(2), repeat=area))


def integer_limit(fmt):
    return {"int4": 7, "e2m1": 4, "e4m3fn": 16, "bf16": 256}[fmt]


def native_case(flat, shape, fmt):
    h, w = shape
    width = 2*w
    height = 2*h

    def value(i, j):
        return flat[i*width+j] if i < height and j < width else 0

    result = [0] * len(flat)
    limit = integer_limit(fmt)
    lhs_max = 0
    for i, j in positions(h, w):
        patch = [[value(2*i+a, 2*j+b) for b in range(4)] for a in range(4)]
        planes = []
        for p in range(4):
            plane_row = []
            for q in range(4):
                lhs = bilinear(INPUT[p], patch, INPUT[q])
                weight0 = WEIGHT_X2[p][0] * WEIGHT_X2[q][0]
                weight1 = WEIGHT_X2[p][2] * WEIGHT_X2[q][2]
                lhs_max = max(lhs_max, abs(lhs))
                assert abs(lhs) <= limit and abs(weight0) <= 4 and abs(weight1) <= 4
                assert fmt != "e2m1" or abs(lhs) in {0, 1, 2, 3, 4}
                plane_row.append(lhs * (weight0 - weight1))
            planes.append(plane_row)
        assert planes[1][1] == 0
        for a, b in positions(2, 2):
            result[(2*i+a)*width+2*j+b], remainder = divmod(bilinear(OUTPUT[a], planes, OUTPUT[b]), 4)
            assert remainder == 0
    expected = [value(i, j) - value(i+2, j+2) for i, j in positions(height, width)]
    assert result == expected
    reconstructed = result.copy()
    for i in range(height-3, -1, -1):
        for j in range(width-3, -1, -1):
            reconstructed[i*width+j] += reconstructed[(i+2)*width+j+2]
    assert reconstructed == flat
    return {"input": flat, "output": result, "max_lhs": lhs_max, "last_plane_zero": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = load_protocol()
    args.output.mkdir(parents=True, exist_ok=True)
    ranks = [rank_case(shape, plane, model, protocol["axis"])
             for shape, plane, model in itertools.product(protocol["rank_shapes"], protocol["central_planes"], protocol["rank_models"])]
    (args.output / "ranks.json").write_text(json.dumps(ranks, separators=(",", ":")) + "\n")
    with (args.output / "native.jsonl").open("w") as stream:
        for shape, (fmt, size) in itertools.product(protocol["native_shapes"], protocol["native_formats"].items()):
            for flat in source_cases(shape, size):
                record = {"shape": shape, "format": fmt, **native_case(flat, shape, fmt)}
                stream.write(json.dumps(record, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
