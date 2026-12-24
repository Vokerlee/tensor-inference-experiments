"""Certify a finite BF16 decoder suffix and a banked whole-vector replay code.

The stored trace supplies shapes and operator options only. Signals and
coefficients here are a constructive witness, not a trained model.
"""

from __future__ import annotations

import argparse
import gzip
import json
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "reports/statistics/2026-12-01-decoder-source-consumers/sdxl-source-consumers-options-20261201.json.gz"
GROUPS = 32
SITES = 1 << 19
TOLERANCE = Q(1, 10**6)
NEUTRAL = (1, -1, 1, -1)
ACTIVE = (0, 1, 1, 2)
BIAS = Q(-103, 2)


def trace_contract() -> dict:
    raw = TRACE.read_bytes()
    nodes = json.loads(gzip.decompress(raw))["events"]
    norm, activation, projection = nodes[161:164]
    assert len(nodes) == 164
    assert [op["operation"].split(".")[1] for op in nodes[161:]] == [
        "group_norm", "silu", "conv2d",
    ]
    assert norm["operator_options"] == {"eps": 1e-6, "num_groups": GROUPS}
    assert norm["inputs"][0]["shape"] == [1, 128, 1024, 1024]
    assert projection["inputs"][1]["shape"] == [3, 128, 3, 3]
    assert projection["outputs"][0]["shape"] == [1, 3, 1024, 1024]
    for first, second in zip(nodes[160:163], nodes[161:164]):
        assert first["outputs"][0]["storage"] == second["inputs"][0]["storage"]
    for node in (norm, activation, projection):
        for tensor in node["inputs"] + node["outputs"]:
            assert tensor["dtype"] == "torch.bfloat16"
    return {"path": str(TRACE.relative_to(ROOT)), "sha256": sha256(raw).hexdigest(),
            "nodes": [161, 162, 163], "weights": "constructed"}


def bf16(x: Q) -> Q:
    """Round to nearest, ties to even. This witness uses only normal values or zero."""
    if not x:
        return Q(0)
    size = abs(x)
    exponent = size.numerator.bit_length() - size.denominator.bit_length()
    if size < Q(2) ** exponent:
        exponent -= 1
    assert -126 <= exponent < 127
    unit = Q(2) ** (exponent - 7)
    return unit * round(x / unit)


def certified_round(lo: Q, hi: Q) -> Q:
    assert lo <= hi and bf16(lo) == bf16(hi)
    return bf16(lo)


def gate(x: int, gain: Q, mean: Q) -> tuple[Q, Q]:
    # Both constructed populations have variance one. The denominator
    # lies between 1 and 1 + epsilon/2. Bound exp by a positive series.
    z = (x - mean) * gain
    y = certified_round(*sorted((z, z / (1 + TOLERANCE / 2))))
    term = total = Q(1)
    for k in range(1, 33):
        term *= abs(y) / k
        total += term
    ratio = abs(y) / 33
    assert ratio < 1
    upper = total + term * ratio / (1 - ratio)
    lo, hi = (1 / upper, 1 / total) if y >= 0 else (total, upper)
    return y, certified_round(*sorted((y / (1 + lo), y / (1 + hi))))


def pair(x: int, y: int, mean: Q) -> tuple[Q, Q]:
    return 3 * gate(x, Q(1), mean)[1], 2 * gate(y, Q(3, 2), mean)[1]


def signal_certificate() -> dict:
    contributions = {}
    dyadics = [BIAS]
    for last, mu in ((NEUTRAL, Q(0)), (ACTIVE, Q(1, 2))):
        for red, green in product((-1, 1), repeat=2):
            window = (red, -red, green, -green) + last
            assert sum(window) == len(window) * mu
            assert sum((u - mu) ** 2 for u in window) == len(window)
            for x, y in zip(window[::2], window[1::2]):
                dyadics.extend(pair(x, y, mu))
        contributions[mu] = [sum(pair(v, -v, mu)) for v in (-1, 1)]
    # Any tree over the exact dyadic products and bias stays in FP32.
    unit = max(x.denominator for x in dyadics)
    assert all(unit % x.denominator == 0 for x in dyadics)
    bound = (2 * GROUPS + 1) * max(map(abs, dyadics)) * unit
    assert bound < 2**24
    same, other = contributions[0]
    assert same == other
    offset = BIAS + (GROUPS - 1) * same
    levels = [bf16(offset + z) for z in contributions[Q(1, 2)]]
    tail = [bf16(offset + sum(pair(x, y, Q(1, 2))))
            for x, y in zip(ACTIVE[::2], ACTIVE[1::2])]
    gap = abs(levels[1] - levels[0])
    assert gap > Q(1, 4)
    assert not set(product(levels, repeat=2)).intersection([tuple(tail)])
    return {"neutral": str(same), "active": list(map(str, contributions[Q(1, 2)])),
            "prefix_final_levels": list(map(str, levels)), "gap": str(gap),
            "tail_rgb": [*map(str, tail), "0"], "exact_product_denominator": unit,
            "scaled_sum_bound": int(bound)}


def bank(i: int, j: int, groups: int) -> int:
    """One color per disjoint matching of an even complete graph."""
    pivot = groups - 1
    return i if j == pivot else ((i + j) * pow(2, -1, pivot)) % pivot


def verify_layout(groups: int, sites: int) -> dict:
    assert groups % 2 == 0 and sites % groups == 0
    stripes = sites // groups
    edges = [[] for _ in range(groups - 1)]
    for i in range(groups):
        for j in range(i + 1, groups):
            edges[bank(i, j, groups)].append((i, j))
    for matching in edges:
        assert sorted(v for edge in matching for v in edge) == list(range(groups))

    def location(i: int, j: int) -> tuple[int, int]:
        a, b = sorted((i, j))
        color = bank(a, b, groups)
        return color, edges[color].index((a, b))

    # Offsets in different stripes use disjoint copies of this layout.
    # A row owns both signs at one site. Labels below are source addresses.
    cells = {}
    for column in range(groups):
        reads, writes = set(), set()
        for row in range(groups):
            if row == column:
                continue
            key = location(row, column)
            label = (row, column)
            if row > column:
                assert key not in cells
                cells[key] = {label}
            else:
                reads.add(key[0])
                cells[key].add(label)
            writes.add(key[0])
        assert len(writes) == groups - 1 and len(reads) == column

    for wanted in range(groups):
        raw = {(row, wanted) for row in range(groups)}
        decoded = {(wanted, wanted)}
        for column in range(groups):
            if column != wanted:
                code = cells[location(wanted, column)]
                assert len(code) == 2 and len(code & raw) == 1
                decoded.update(code - raw)
        assert decoded == {(wanted, col) for col in range(groups)}
    assert all(((x ^ y) ^ y) == x for x, y in product(range(4), repeat=2))
    return {"banks": len(edges), "bits_per_bank": groups * stripes,
            "retained_bits": 2 * len(cells) * stripes, "replay_sites": stripes,
            "encode_reads": len(cells) * stripes,
            "encode_writes": 2 * len(cells) * stripes,
            "decode_reads": (groups - 1) * stripes}


def small_oracle() -> dict:
    # Two groups, two sites, one bit per group. Enumerate every cell of a
    # possible nonlinear code. Each requested row can select its own probe.
    def accepts(cell: int, row: int, column: int) -> bool:
        lookup = {}
        for record in range(16):
            if cell >> record & 1:
                view = (record >> (2 * column)) & 3
                answer = (record >> row) & 5
                if lookup.setdefault(view, answer) != answer:
                    return False
        return True

    largest = 0
    admissible = set()
    for cell in range(1, 1 << 16):
        if all(any(accepts(cell, row, col) for col in range(2)) for row in range(2)):
            largest = max(largest, cell.bit_count())
            admissible.add(cell)
    assert largest == 8
    assert any((65535 ^ cell) in admissible for cell in admissible)
    return {"largest_cell": largest, "code_bits": 1, "nonempty_sets": 65535}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    layout = verify_layout(GROUPS, SITES)
    missing = 2 * GROUPS * SITES - layout["retained_bits"]
    spill = missing + missing // GROUPS
    prices = {str(b): min(spill, b * layout["replay_sites"])
              for b in (512, 1024, 1088, 1089, 1090, 1536, 2048)}
    assert spill == 1089 * layout["replay_sites"]
    result = {"trace": trace_contract(), "bf16": signal_certificate(),
              "oracle": small_oracle(), "layout": layout,
              "traffic_bits": {"balanced_spill": spill, "optimum_by_read_width": prices}}
    parser.parse_args().output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
