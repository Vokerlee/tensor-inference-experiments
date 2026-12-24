"""Independently verify recorded separation witnesses, without an alphabet search."""

from __future__ import annotations

import argparse
import functools
import itertools
import json
import math
import struct
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path

from check_trained_rgb import PIN, read_range

REPORT = (Path(__file__).resolve().parents[1] / "data" /
          "trained-rgb-20261225" / "certificate.json")
SCALE = 2**266


def binary(code: int) -> Q:
    """Signed magnitude index on the ordered BF16 grid."""
    fraction = 128 + abs(code) % 128
    exponent = abs(code) // 128
    value = Q(fraction if exponent else fraction - 128) * Q(2) ** (max(exponent, 1) - 134)
    return value if code >= 0 else -value


def from_float(raw: bytes) -> list[Q]:
    rounded = []
    for bits, in struct.iter_unpack("<I", raw):
        high, low = divmod(bits & 0x7fffffff, 65536)
        high += int(low > 32768 or low == 32768 and high % 2)
        assert high < 0x7f80
        rounded.append(binary(-high if bits >> 31 else high))
    return rounded


def load(identity: dict, local: Path | None) -> list[list[Q]]:
    assert identity["revision"] == PIN
    n = int.from_bytes(read_range(0, 8, local), "little")
    assert n + 8 == identity["header_bytes"]
    header = read_range(8, n, local)
    assert sha256(header).hexdigest() == identity["header_sha256"]
    output = []
    for layer, shape in (("conv_norm_out.weight", [128]), ("conv_norm_out.bias", [128]),
                         ("conv_out.weight", [3, 128, 3, 3]), ("conv_out.bias", [3])):
        key = "decoder." + layer
        item = json.loads(header)[key]
        left, right = item["data_offsets"]
        assert item["shape"] == shape and item["dtype"] == "F32"
        assert right - left == 4 * math.prod(shape)
        data = read_range(left + n + 8, right - left, local)
        assert sha256(data).hexdigest() == identity["weights"][key]["sha256"]
        output.append(from_float(data))
    return output


def compare_root(factor: Q, variance: Q, boundary: Q) -> int:
    # Sign of factor / sqrt(variance) - boundary, including exact ties.
    if factor < 0:
        return -compare_root(-factor, variance, -boundary)
    if boundary < 0:
        return 1
    d = factor**2 - variance * boundary**2
    return (d > 0) - (d < 0)


def norm_value(raw: Q, variance: Q, bias: Q) -> Q:
    # The float is only a starting address for a pair of exact bin tests.
    hint = float(raw) / math.sqrt(variance) + float(bias)
    bits = int.from_bytes(struct.pack(">f", abs(hint)), "big") >> 16
    index = -bits if hint < 0 else bits
    for i in range(index - 2, index + 3):
        value = binary(i)
        left = (binary(i - 1) + value) / 2 - bias
        right = (binary(i + 1) + value) / 2 - bias
        if compare_root(raw, variance, left) >= i % 2 and compare_root(
                raw, variance, right) <= -(i % 2):
            return value
    raise AssertionError("no certified normalization bin")


@functools.cache
def sigmoid_product(y: Q) -> Q:
    # Generate rational exp intervals without calling exp. Reduce the
    # argument to 1/2, outward-round after each repeated squaring.
    count = 0
    z = abs(y)
    while z > Q(1, 2):
        z /= 2
        count += 1
    term = total = Q(1)
    for k in range(1, 41):
        term *= z / k
        total += term
    scale = 2**300
    lo = math.floor(scale * total)
    hi = math.ceil(scale * (total + 2 * term * z / 41))
    for _ in range(count):
        lo = lo**2 // scale
        hi = -((-hi**2) // scale)
    def val(p: int) -> Q:
        return y * (scale if y < 0 else p) / (scale + p)
    lower, upper = sorted((val(lo), val(hi)))
    start = int.from_bytes(struct.pack(">f", float(abs(lower))), "big") >> 16
    if y < 0:
        start *= -1
    for i in range(start - 2, start + 3):
        a = binary(i)
        left = a + binary(i - 1)
        right = a + binary(i + 1)
        if left <= 2 * lower <= 2 * upper <= right:
            if i % 2 == 0 or left < 2 * lower and 2 * upper < right:
                return a
    raise AssertionError("no certified activation bin")


def coefficient(x: Q) -> int:
    assert (x * SCALE).denominator == 1
    return int(x * SCALE)


def build(params: list[list[Q]]) -> tuple[dict, list]:
    gain, shift, weight, bias = params
    records = {}
    controls = list(range(65))
    keys = [("background", j) for j in controls]
    keys += [("probe", j) for j in (-4, -2, -1, 0, 1, 2, 4)]
    for g in range(32):
        for kind, j in keys:
            t = [j] * 64 if kind == "probe" else [-16] * (64 - j) + [16] * j
            population = [-1, 1] * 32 + t
            mean = Q(sum(population), 128)
            variance = sum((x - mean)**2 for x in population) / 128 + Q(1, 10**6)
            features = []
            for ch in range(4*g, 4*g+4):
                features.append([
                    sigmoid_product(norm_value((v - mean) * gain[ch], variance, shift[ch]))
                    for v in ((1, -1) if ch % 2 == 0 else (-1, 1))
                ])
            for row in range(3):
                grid, magnitude = [], 0
                for tap in range(9):
                    pairs = []
                    for l in range(4):
                        w = weight[(row * 128 + 4*g + l)*9 + tap]
                        pairs.append([coefficient(v * w) for v in features[l]])
                    values = []
                    envelope = []
                    for signs in itertools.product((0, 1), repeat=2):
                        terms = [pair[signs[l//2]] for l, pair in enumerate(pairs)]
                        values.append(sum(terms))
                        envelope.append(sum(map(abs, terms)))
                    # At a tap the two signs enter through separate lane pairs.
                    assert values[0] + values[3] == values[1] + values[2]
                    grid.append(values)
                    magnitude += max(envelope)
                records[row, g, kind, j] = grid, magnitude
    return records, list(map(coefficient, bias))


def range_of(has: list) -> tuple[int, int]:
    # Affine in the two Boolean variables. Get both support functions.
    center = sum(v[0] for v in has)
    offsets = [v[p] - v[0] for v in has for p in (1, 2)]
    return center + sum(min(0, t) for t in offsets), center + sum(max(0, t) for t in offsets)


def combine(a: list, b: list, factor: int) -> list:
    return [[x + factor * y for x, y in zip(q, r)] for q, r in zip(a, b)]


def path_bound(records: dict, row: int, g: int, fixed: bool) -> tuple[int, int, int]:
    path = [records[row, g, "probe", 0][0]] if fixed else [
        records[row, g, "background", j][0] for j in range(65)
    ]
    limits = list(map(range_of, path))
    gap = max((max(map(abs, range_of(combine(a, b, -1))))
               for a, b in zip(path[1:], path)), default=0)
    return min(x[1] for x in limits), max(x[0] for x in limits), gap

def verify(data: dict, model: tuple, key: str) -> dict:
    rows, bias = model
    groups = data["witnesses"][key]
    assert [row["group"] for row in groups] == list(range(32))
    depth = 1152 if key == "serial" else 11
    # Charge all products and sums with independent underflow slack.
    relative = (1 + Q(1, 2**24))**depth - 1
    errors, paths = {}, {}
    for c in range(3):
        absolute = abs(bias[c])
        for g in range(32):
            paths[c, g] = path_bound(rows, c, g, key == "fixed_background")
            absolute += max(z[1] for idx, z in rows.items() if idx[:2] == (c, g))
        assert absolute < SCALE * 2**64
        errors[c] = math.ceil(relative * absolute) + (SCALE >> 132)

    margins = []
    size = 1
    for group in groups:
        g, k = group["group"], group["corner"]
        alphabet = group["alphabet"]
        assert k in (0, 2, 6, 8)
        assert alphabet and sorted(set(alphabet)) == alphabet and set(alphabet) <= set(range(4))
        size *= len(alphabet)
        for (x, y), proof in zip(itertools.combinations(alphabet, 2), group["witnesses"], strict=True):
            claimed, c, p, q = proof
            assert p < q and (key != "opposite" or p == -q)
            a, b = rows[c, g, "probe", p][0], rows[c, g, "probe", q][0]
            lhs = abs((a[k][x] - a[k][y]) - (b[k][x] - b[k][y]))
            d = max(map(abs, range_of(combine(a, b, -1))))
            lo, hi = range_of(combine(a, b, 1))
            low, high, jump = zip(*(paths[c, h] for h in range(32) if h != g))
            bound = Q(max(max(jump), hi + 2*(sum(low) + bias[c]),
                          -lo - 2*(sum(high) + bias[c])) + d, 2 * SCALE)
            error = Q(errors[c], SCALE)
            operand = bound + error
            bf_error = operand / 256 + Q(1, 2**134)
            distance = 0
            if key == "byte":
                assert operand + bf_error < Q(254, 255)
                distance = Q(2, 255)
            collision = 2 * error + (2 * bf_error + distance) * Q(256, 255)
            assert claimed > 0
            # Re-derive admissibility, without relying on the reported margin.
            margin = Q(lhs, SCALE) - 2 * collision
            assert margin > 0
            margins.append(margin)

    # In the oriented traversal, the predecessor patch for each unknown
    # always lies in the early rectangle. Check the geometric endpoints.
    for k in {row["corner"] for row in groups}:
        for index, length in zip(divmod(k, 3), (512, 1024)):
            direction = 1 - index
            for site in ((2, length-1) if direction < 0 else (0, length-3)):
                # k=2 sees preceding positions, k=0 sees larger indices.
                origin = site + direction
                assert 1 <= origin <= length - 2
                assert origin + index - 1 == site
    bits = (size.bit_length() - 1) * (510 * 1022)
    assert bits == data["summary"][key]["certified_bits"]
    return {"pairs": len(margins), "symbols": size, "lower_bits": bits,
            "smallest_gap_above_test": float(min(margins)) if margins else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(REPORT.read_text())
    model = build(load(data["trace"], args.local))
    result = {k: verify(data, model, k)
              for k in ("balanced", "opposite", "serial", "byte", "fixed_background")}
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
