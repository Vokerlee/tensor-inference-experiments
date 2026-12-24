"""Bound information surviving an SDXL decoder suffix using trained coefficients.

All input words are constructed at the GroupNorm boundary. Only four
parameter ranges from the trace revision are accessed. No model is run.
"""

from __future__ import annotations

import argparse
import gzip
import json
import struct
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations
from math import isqrt, prod
from pathlib import Path
from urllib.request import Request, urlopen

from check_late_group_replay import GROUPS, SITES, TOLERANCE, TRACE, trace_contract

PIN = "462165984030d82259a11f4367a4eed129e94a7b"
URL = (
    "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/"
    + PIN + "/vae/diffusion_pytorch_model.safetensors"
)
PARAMETERS = {
    "decoder.conv_norm_out.weight": [128],
    "decoder.conv_norm_out.bias": [128],
    "decoder.conv_out.weight": [3, 128, 3, 3],
    "decoder.conv_out.bias": [3],
}
WORDS = ((1, -1, 1, -1), (1, -1, -1, 1), (-1, 1, 1, -1), (-1, 1, -1, 1))
CORNERS = (0, 2, 6, 8)
PROBES = (-4, -2, -1, 0, 1, 2, 4)
STEPS = 64
AMPLITUDE = 16
UNIT = 1 << 266  # exact product grid even for two BF16 subnormals
HALF_ULP = UNIT >> 134
VARIABLE = (512 - 2) * (1024 - 2)


def read_range(start: int, length: int, local: Path | None) -> bytes:
    if start < 0 or not 1 <= length <= 1 << 19:
        raise ValueError("outside the allowed header or parameter range")
    if local is not None:
        with local.open("rb") as stream:
            stream.seek(start)
            data = stream.read(length)
    else:
        span = f"{start}-{start + length - 1}"
        request = Request(URL, headers={"Range": f"bytes={span}", "Accept-Encoding": "identity"})
        with urlopen(request, timeout=60) as response:
            if response.status != 206 or not response.headers.get(
                "Content-Range", ""
            ).startswith(f"bytes {span}/"):
                raise ValueError("refusing a full or unrelated response")
            data = response.read(length + 1)
    if len(data) != length:
        raise ValueError("incorrect response length")
    return data


def rounded(value: Q) -> Q:
    if not value:
        return Q(0)
    x = abs(value)
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if x < Q(2) ** e:
        e -= 1
    assert e < 127
    step = Q(2) ** max(e - 7, -133)
    return step * round(value / step)


def read_parameters(local: Path | None) -> tuple[list, dict]:
    trace = trace_contract()
    assert json.loads(gzip.decompress(TRACE.read_bytes()))["checkpoint"]["revision"] == PIN
    size, = struct.unpack("<Q", read_range(0, 8, local))
    header = read_range(8, size, local)
    entries = json.loads(header)
    trace.update(revision=PIN, header_sha256=sha256(header).hexdigest(),
                 header_bytes=size + 8, weights={})
    tensors = []
    for key, shape in PARAMETERS.items():
        spec = entries[key]
        start, stop = spec["data_offsets"]
        assert spec["shape"] == shape and spec["dtype"] == "F32"
        assert stop - start == 4 * prod(shape)
        data = read_range(8 + size + start, stop - start, local)
        trace["weights"][key] = dict(sha256=sha256(data).hexdigest(), bytes=len(data))
        tensors.append([rounded(Q(x)) for x, in struct.iter_unpack("<f", data)])
    return tensors, trace


def enclosure(a: Q, b: Q) -> Q:
    x, y = rounded(a), rounded(b)
    if x != y:
        raise ArithmeticError("uncertain rounding interval")
    return x


def activation(x: int, mean: Q, variance: Q, gain: Q, shift: Q) -> Q:
    # Rational enclosure of inverse standard deviation, exact affine operands.
    inv_square = 1 / (variance + TOLERANCE)
    grid = 1 << 192
    n = isqrt(inv_square.numerator * grid**2 // inv_square.denominator)
    factor = gain * (x - mean)
    z = enclosure(shift + factor * n / grid, shift + factor * (n + 1) / grid)
    # Decimal.exp rounds to nearest. Enclose it by its two neighbors.
    with localcontext() as ctx:
        ctx.prec = 200
        exponent = Decimal(-z.numerator) / Decimal(z.denominator)
        assert Q(exponent) == -z and abs(z) < 200
        v = exponent.exp()
        return enclosure(z / (1 + Q(v.next_minus())), z / (1 + Q(v.next_plus())))


def scaled(x: Q) -> int:
    result = x * UNIT
    assert result.denominator == 1
    return int(result)


def stats():
    # The prefix has zero mean and unit second moment. Each late part
    # either has a constant value or a controlled share of +16 and -16.
    for a in PROBES:
        yield Q(a, 2), Q(1, 2) + Q(a * a, 4)
    for k in range(STEPS + 1):
        mean = Q(AMPLITUDE * (2 * k - STEPS), 2 * STEPS)
        yield mean, Q(1 + AMPLITUDE**2, 2) - mean**2


def activations(g: int, gamma: list, beta: list) -> list:
    table = []
    for mean, variance in stats():
        lanes = range(4 * g, 4 * g + 4)
        values = {(j, x): activation(x, mean, variance, gamma[j], beta[j])
                  for j in lanes for x in (-1, 1)}
        table.append([[values[j, word[j % 4]] for j in lanes] for word in WORDS])
    return table


def interval(table: list) -> tuple[int, int]:
    return sum(map(min, table)), sum(map(max, table))


def subtract(first: list, second: list) -> list:
    return [[x - y for x, y in zip(a, b)] for a, b in zip(first, second)]


@dataclass
class Response:
    probes: list
    ceiling: int
    floor: int
    gap: int
    norm: int


def response(channel: int, g: int, kernel: list, values: list, control: bool) -> Response:
    # A patch can use a different word at each of its nine positions.
    taps = [[kernel[(128 * channel + j) * 9 + k] for j in range(4 * g, 4 * g + 4)]
            for k in range(9)]
    tables = []
    norm = 0
    for setting in values:
        table, bound = [], 0
        for tap in taps:
            terms = [[scaled(w * x) for w, x in zip(tap, word)] for word in setting]
            bound += max(sum(map(abs, row)) for row in terms)
            table.append(list(map(sum, terms)))
        norm = max(norm, bound)
        tables.append(table)
    path = [tables[PROBES.index(0)]] if control else tables[len(PROBES):]
    low = min(interval(t)[1] for t in path)
    high = max(interval(t)[0] for t in path)
    jump = max((max(map(abs, interval(subtract(a, b)))) for a, b in zip(path, path[1:])),
               default=0)
    return Response(tables[:len(PROBES)], low, high, jump, norm)

def coverage(tables: list[Response], bias: int, g: int, depth: int):
    target = tables[g].probes
    others = tables[:g] + tables[g + 1:]
    upper_at_low = sum(x.ceiling for x in others) + bias
    lower_at_high = sum(x.floor for x in others) + bias
    jump = max(x.gap for x in others)
    magnitude = sum(x.norm for x in tables) + abs(bias)
    # BF16 products fit FP32 precision. Allow additive errors of half
    # the least FP32 subnormal at all 2304 products and additions.
    # The chosen allowance dominates their propagated sum.
    assert magnitude < UNIT * 2**64
    accum = (magnitude * depth + (1 << 24) - depth - 1) // ((1 << 24) - depth)
    accum += UNIT >> 132
    for i, j in combinations(range(len(target)), 2):
        a, b = target[i], target[j]
        difference = subtract(a, b)
        double_mid = [[x + y for x, y in zip(q, r)] for q, r in zip(a, b)]
        lo, hi = interval(double_mid)
        residual = max(0, hi + 2 * upper_at_low, -lo - 2 * lower_at_high, jump)
        bound = (residual + max(map(abs, interval(difference))) + 1) // 2
        # If both final answers matched in BOTH contexts, the ideal
        # difference of differences would satisfy this upper bound.
        limit = 4 * bound + 1024 * (accum + HALF_ULP)
        interior = 255 * (257 * (bound + accum) + 256 * HALF_ULP) < 254 * 256 * UNIT
        yield i, j, difference, limit, interior


def largest_clique(edges: dict) -> tuple[int, ...]:
    for length in range(len(WORDS), 0, -1):
        for subset in combinations(range(len(WORDS)), length):
            if all(edge in edges for edge in combinations(subset, 2)):
                return subset
    raise AssertionError("a single vertex is always feasible")


def analyze(rows: list, bias: list, *, depth: int, pixels: bool = False,
            opposite: bool = False) -> dict:
    certificates = []
    for g in range(GROUPS):
        edges = {k: {} for k in CORNERS}
        for c, tables in enumerate(rows):
            for i, j, diff, limit, interior in coverage(tables, scaled(bias[c]), g, depth):
                if opposite and PROBES[i] != -PROBES[j]:
                    continue
                if pixels and not interior:
                    continue
                for corner in CORNERS:
                    for m, n in combinations(range(len(WORDS)), 2):
                        signal = abs(diff[corner][m] - diff[corner][n])
                        # An interior byte spans at most 2/255 raw RGB units.
                        margin = 255 * (255 * signal - limit) - (1024 * UNIT if pixels else 0)
                        if margin > 0 and margin > edges[corner].get((m, n), (0,))[0]:
                            edges[corner][m, n] = (margin, c, PROBES[i], PROBES[j])
        candidates = [(largest_clique(edges[k]), k) for k in CORNERS]
        clique, corner = max(candidates, key=lambda pair: len(pair[0]))
        proofs = [edges[corner][edge] for edge in combinations(clique, 2)]
        certificates.append(dict(group=g, alphabet=clique, corner=corner, witnesses=proofs))

    count = prod(len(row["alphabet"]) for row in certificates)
    lower = (count.bit_length() - 1) * VARIABLE
    return dict(fixed_depth=depth, observed="byte" if pixels else "BF16",
                opposite_only=opposite, joint_alphabet=count,
                group_sizes=[len(row["alphabet"]) for row in certificates],
                certified_bits=lower, exceeds_three_bf16_words=lower > SITES * 48,
                certificates=certificates)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="already available pinned safetensors file")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (gain, shift, weights, bias), trace = read_parameters(args.local)
    assert SITES % STEPS == 0
    values = [activations(g, gain, shift) for g in range(GROUPS)]
    results = {}
    for control in (False, True):
        rows = [[response(c, g, weights, values[g], control) for g in range(GROUPS)]
                for c in range(3)]
        if control:
            results["fixed_background"] = analyze(rows, bias, depth=11)
        else:
            results["balanced"] = analyze(rows, bias, depth=11)
            results["opposite"] = analyze(rows, bias, depth=11, opposite=True)
            results["serial"] = analyze(rows, bias, depth=1152)
            results["byte"] = analyze(rows, bias, depth=11, pixels=True)
    summary = {k: {field: value for field, value in item.items() if field != "certificates"}
               for k, item in results.items()}
    document = {"trace": trace, "variable_sites": VARIABLE, "reference_bits": 48 * SITES,
                "unit": UNIT, "summary": summary,
                "witnesses": {k: item["certificates"] for k, item in results.items()}}
    args.output.write_text(json.dumps(document, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
