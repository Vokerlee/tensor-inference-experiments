"""Optimize contiguous native issue plans under matched receiving tolerance."""

import argparse
import gzip
from itertools import product
import json
from pathlib import Path

from attention_packet_operands import make_boxes, matched, semantic_errors
from attention_value_certificate import PROTOCOL as CAPTURE, ROOT, heads


PROTOCOL = ROOT / "data/attention-packet-selection-20261216/protocol.json"
MENUS = {"direct": ("direct",), "rebase": ("rebase",), "mixed": ("direct", "rebase")}


def plans(boxes, rows, width, n, menu, evidence):
    dimension = 128 * len(rows)
    zeros = (0,) * dimension
    options = {}
    for start in range(0, n, 2 * width):
        branches = []
        for variant in MENUS[menu]:
            candidates = [boxes[row].get((start, variant)) for row in rows]
            if all(candidate is not None for candidate in candidates):
                end = candidates[0][0]
                assert all(candidate[0] == end for candidate in candidates)
                transfer = tuple(x for candidate in candidates for x in candidate[evidence])
                branches.append((end, variant, transfer))
        branches.append((min(n, start + 2 * width), "bf16", zeros))
        options[start] = branches
    return options


def optimize(boxes, row_indices, width, n, menu, kind, limits):
    evidence = 1 if kind == "signed" else 2
    options = plans(boxes, row_indices, width, n, menu, evidence)
    bound = tuple(x for row in row_indices for x in [limits[row]] * 128)
    zero = (0,) * len(bound)
    suffix_min = {n: zero}
    for start, choices in reversed(list(options.items())):
        sums = [tuple(a + b for a, b in zip(delta, suffix_min[end], strict=True)) for end, _, delta in choices]
        suffix_min[start] = tuple(map(min, zip(*sums, strict=True)))
    best = [(i, min(n, i + 2 * width), "bf16") for i in options]

    def visit(start, total, prefix):
        nonlocal best
        physical_floor = -(-(n - start) // (4 * width))
        if len(prefix) + physical_floor >= len(best):
            return
        if any(a + b > limit for a, b, limit in zip(total, suffix_min[start], bound, strict=True)):
            return
        if start == n:
            best = prefix
            return
        for end, mode, delta in options[start]:
            sums = tuple(a + b for a, b in zip(total, delta, strict=True))
            visit(end, sums, [*prefix, (start, end, mode)])

    visit(0, zero, [])
    return best


def ledger(schedules, spec):
    catalog = {(a, b, "bf16" if mode == "bf16" else "e4m3fn") for path in schedules for a, b, mode in path}
    issues = sum(map(len, schedules))
    return dict(issues=issues, bf16_issues=sum(mode == "bf16" for path in schedules for _, _, mode in path),
                rhs_panels=len(catalog), lhs_bytes=issues * spec["lhs_bytes"],
                return_bytes=issues * spec["output_lanes"] * spec["return_bytes_per_lane"],
                rhs_catalog_bytes=len(catalog) * spec["lhs_bytes"] * spec["output_lanes"])


def controls(head, raw_p, raw_v, ep, ev, spec):
    width = spec["logical_key_block"]
    n = len(raw_v)
    p, v = matched(raw_p, raw_v, ep, ev)
    boxes = [make_boxes(row, v, width) for row in p]
    scale = max(max(map(abs, row)) for row in raw_v)
    source_scales = [sum(row) * scale for row in raw_p]
    base = [(i, min(n, i + 2 * width), "bf16") for i in range(0, n, 2 * width)]
    baseline = ledger([base] * len(p), spec)
    baseline_error = [semantic_errors(a, raw_v, b, v, base, width) for a, b in zip(raw_p, p, strict=True)]
    record = dict(head=head, keys=n, baseline=baseline, baseline_vs_capture=baseline_error,
                  source_scales=source_scales, plans=[])
    indices = list(range(len(p)))
    for menu, k, evidence in product(spec["menus"], spec["tolerance_denominators"], ("signed", "exact")):
        limits = [s // k for s in source_scales]
        private = [optimize(boxes, [row], width, n, menu, evidence, limits) for row in indices]
        shared = optimize(boxes, indices, width, n, menu, evidence, limits)
        item = dict(menu=menu, denominator=k, evidence=evidence)
        for label, paths in (("individual", private), ("shared", [shared] * len(p))):
            item[label] = dict(paths=paths, costs=ledger(paths, spec),
                               error_vs_capture=[semantic_errors(a, raw_v, b, v, path, width)
                                                 for a, b, path in zip(raw_p, p, paths, strict=True)])
        record["plans"].append(item)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    spec, capture = (json.loads(path.read_bytes()) for path in (PROTOCOL, CAPTURE))
    assert spec["key_blocks_per_packet"] == {"bf16": 2, "e4m3fn": 4}
    cases = [controls(head, p, v, ep, ev, spec) for head, p, v, ep, ev in heads(capture)]
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps({"cases": cases}, separators=(",", ":")).encode(), mtime=0))
    print(json.dumps({"heads": len(cases)}, sort_keys=True))


if __name__ == "__main__":
    main()
