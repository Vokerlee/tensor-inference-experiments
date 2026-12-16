"""Rebase captured probability codes and test reusable per-block scales."""

import argparse
from collections import defaultdict
import gzip
import io
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from attention_selective_precision import probability_error
from attention_value_certificate import PROTOCOL as CAPTURE, ROOT, heads
from conv_packet_coalescing import native_cover, ordered
from learned_column_observer_inputs import checked


PROTOCOL = ROOT / "data/attention-native-coalescing-20261216/protocol.json"
ZERO = (-2048, 2048)


def scalar_interval(value, exponent, fmt):
    if not value:
        return ZERO
    trailing = (value & -value).bit_length() - 1
    odd = value >> trailing
    e = exponent + trailing
    width = odd.bit_length()
    assert width <= 4
    if fmt == "u4":
        return e - (4 - width), e
    normalized = odd << (4 - width)
    top = 4 if normalized == 15 else 5
    return e - (4 - width) - top, e + 9


def intersection(intervals):
    lower = max(lo for lo, _ in intervals)
    upper = min(hi for _, hi in intervals)
    return (lower, upper) if lower <= upper else None


def block_domains(p, exponent, mask, width, method, fmt):
    domains, original, nonzero = [], [], []
    for i, decision in enumerate(mask):
        tile = p[i * width:(i + 1) * width]
        if decision != 4:
            domains.append(None)
            original.append(None)
            nonzero.append(False)
            continue
        decoded = [a + b for a, b in zip(tile, probability_error(tile, 4, method), strict=True)]
        need = (max(tile) + 14) // 15
        header = exponent + (max(need, 1) - 1).bit_length()
        interval = intersection([scalar_interval(value, exponent, fmt) for value in decoded])
        assert interval is not None and interval[0] <= header <= interval[1]
        domains.append(interval)
        original.append(header)
        nonzero.append(any(decoded))
    return domains, original, nonzero


def pack(domains, original, capacity):
    held = [span if span == ZERO or s is None else (s, s)
            for span, s in zip(domains, original, strict=True)]
    fixed = ordered(held, capacity, 1)
    adjacent = ordered(domains, capacity, 1)
    return {
        "fixed": [(s, batch) for s, batch in fixed if s is not None],
        "adjacent": [(s, batch) for s, batch in adjacent if s is not None],
        "gather": native_cover(domains, capacity),
    }


def contracts(rows, count, kind, bound):
    edges = []
    total = len(rows)
    origin = total + count
    for q, record in enumerate(rows):
        domains, original, nonzero = (record[k] for k in ("domains", "original", "nonzero"))
        for b, (span, header, active) in enumerate(zip(domains, original, nonzero, strict=True)):
            if not active:
                continue
            lower, upper = (header, header) if kind == "original" else span
            edges.extend(((total + b, q, lower), (q, total + b, -upper)))
    if bound is not None:
        for b in range(count):
            edges.extend(((origin, total + b, -bound), (total + b, origin, -bound)))
    return origin + 1, edges


def scale_certificate(nodes, edges):
    lower = [0] * nodes
    from_edge = [None] * nodes
    for _ in range(nodes):
        updated = None
        for i, (u, v, weight) in enumerate(edges):
            candidate = lower[u] + weight
            if candidate > lower[v]:
                lower[v] = candidate
                updated = v
                from_edge[v] = i
        if updated is None:
            return dict(scales=lower)
    node = updated
    for _ in range(nodes):
        node = edges[from_edge[node]][0]
    root = node
    reverse = []
    while True:
        index = from_edge[node]
        reverse.append(index)
        node = edges[index][0]
        if node == root:
            break
    assert sum(edges[i][2] for i in reverse) > 0
    return dict(cycle=list(reversed(reverse)))


def source(spec):
    payload = checked(spec["selective_archive"], spec["selective_sha256"])
    with ZipFile(io.BytesIO(payload)) as archive:
        cases = json.loads(gzip.decompress(archive.read("summary.json.gz")))["cases"]
    sources = {}
    for row in cases:
        if row["width"] != spec["source_block"]:
            continue
        key = tuple(row["head"]), row["method"]
        sources.setdefault(key, []).append(row)
    return sources


def fixtures(spec, capture):
    prior = source(spec)
    for head, probabilities, _, exponent, _ in heads(capture):
        for method in ("nearest", "prefix"):
            cases = prior[tuple(head), method]
            assert [row["query"] for row in cases] == list(range(len(probabilities)))
            for idx, configuration in enumerate(cases[0]["budgets"]):
                assert configuration["menu"] == [4, 32]
                for selector in spec["selectors"]:
                    masks = [row["budgets"][idx]["best"][selector][1] for row in cases]
                    key = dict(head=head, method=method, denom=configuration["denominator"], selector=selector)
                    yield key, probabilities, exponent, masks


def measure(key, p, exponent, masks, spec, fmt):
    width = spec["source_block"]
    capacity = spec["lhs_bytes"] * 8 // (spec["formats"][fmt] * width)
    rows = []
    for row, mask in zip(p, masks, strict=True):
        domains, original, nonzero = block_domains(row, exponent, mask, width, key["method"], fmt)
        rows.append(dict(domains=domains, original=original, nonzero=nonzero,
                         packs=pack(domains, original, capacity)))
    count = len(masks[0])
    certificates = {}
    for tag, kind, limit in (("original", "original", None), ("row_only", "rebase", 0),
                              ("shared_rhs", "rebase", spec["rhs_shift_limit"])):
        certificates[tag] = scale_certificate(*contracts(rows, count, kind, limit))
    return dict(key=key, format=fmt, rows=rows, factor=certificates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    spec, capture = (json.loads(path.read_bytes()) for path in (PROTOCOL, CAPTURE))
    records = [measure(key, p, exponent, masks, spec, fmt)
               for key, p, exponent, masks in fixtures(spec, capture) for fmt in spec["formats"]]
    target.mkdir(parents=True, exist_ok=False)
    (target / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps({"cases": records}, separators=(",", ":")).encode(), mtime=0))
    print(json.dumps({"settings": len(records)}))


if __name__ == "__main__":
    main()
