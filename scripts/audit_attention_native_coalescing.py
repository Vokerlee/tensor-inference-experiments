"""Verify exact native code domains, packed issues and shared-scale witnesses."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from attention_native_coalescing import CAPTURE, PROTOCOL, ZERO, fixtures
from audit_attention_selective_precision import residue
from audit_conv_packet_coalescing import ordered_optimum, reverse_cover


def canonical(n, exp):
    while n % 2 == 0:
        n //= 2
        exp += 1
    return n, exp


def table(fmt):
    by_odd = defaultdict(set)
    if fmt == "u4":
        entries = [(n, 0) for n in range(1, 16)]
    else:
        entries = [(raw & 7, -9) if raw < 8 else (8 + (raw & 7), (raw >> 3) - 10)
                   for raw in range(1, 127)]
    for significand, exponent in entries:
        odd, e = canonical(significand, exponent)
        by_odd[odd].add(e)
    return by_odd


def domains(p, exponent, width, mask, method, by_odd):
    edges = []
    originals = []
    active = []
    for i, decision in enumerate(mask):
        tile = p[i*width:(i + 1)*width]
        if decision != 4:
            edges.append(None)
            originals.append(None)
            active.append(False)
            continue
        values = {a + e for a, e in zip(tile, residue(tile, 4, method), strict=True)} - {0}
        scale = exponent
        peak = max(tile)
        while peak > 15:
            peak = (peak + 1) // 2
            scale += 1
        originals.append(scale)
        active.append(bool(values))
        if not values:
            edges.append(list(ZERO))
        else:
            allowed = None
            for value in values:
                odd, e = canonical(value, exponent)
                compatible = {e - bias for bias in by_odd[odd]}
                allowed = compatible if allowed is None else allowed & compatible
            assert allowed and scale in allowed
            low, high = min(allowed), max(allowed)
            assert allowed == set(range(low, high + 1))
            edges.append([low, high])
    return edges, originals, active


def validate_packets(row, assigned, policy, cap):
    values = row["domains"]
    if policy == "fixed":
        allowed = [span if span == list(ZERO) or orig is None else [orig, orig]
                   for span, orig in zip(values, row["original"], strict=True)]
    else:
        allowed = values
    packets = row["packs"][policy]
    included = [i for _, indices in packets for i in indices]
    assert sorted(included) == [i for i, value in enumerate(assigned) if value == 4]
    for header, indices in packets:
        assert 0 < len(indices) <= cap
        assert all(allowed[k][0] <= header <= allowed[k][1] for k in indices)
        if policy != "gather":
            assert indices == list(range(indices[0], indices[0] + len(indices)))
    if policy == "gather":
        assert len(packets) == reverse_cover(allowed, cap)
    else:
        assert len(packets) == ordered_optimum(allowed, cap, 1) - allowed.count(None)
    return len(packets)


def build_system(rows, columns, name, bound):
    qn = len(rows)
    edges = []
    for q, row in enumerate(rows):
        for block, active in enumerate(row["nonzero"]):
            if active:
                if name == "original":
                    mn = mx = row["original"][block]
                else:
                    mn, mx = row["domains"][block]
                edges.append((qn + block, q, mn))
                edges.append((q, qn + block, -mx))
    origin = qn + columns
    if bound is not None:
        for k in range(qn, origin):
            edges.append((origin, k, -bound))
            edges.append((k, origin, -bound))
    return origin + 1, edges


def certify_factor(nodes, edges, certificate):
    # Independent cycle check allowing missing edges and parallel bounds.
    absent = -10**12
    longest = [[absent] * nodes for _ in range(nodes)]
    for j in range(nodes):
        longest[j][j] = 0
    for u, v, weight in edges:
        longest[u][v] = max(longest[u][v], weight)
    for k in range(nodes):
        for u, row in enumerate(longest):
            prefix = row[k]
            if prefix == absent:
                continue
            for v, suffix in enumerate(longest[k]):
                if suffix != absent:
                    row[v] = max(row[v], prefix + suffix)
    feasible = all(longest[i][i] == 0 for i in range(nodes))
    if feasible:
        entries = certificate["scales"]
        assert len(entries) == nodes and all(type(x) is int for x in entries)
        assert all(entries[v] - entries[u] >= weight for u, v, weight in edges)
    else:
        cycle = [edges[i] for i in certificate["cycle"]]
        assert cycle and all(a[1] == b[0] for a, b in zip(cycle, cycle[1:] + cycle[:1], strict=True))
        assert sum(edge[2] for edge in cycle) > 0
    return feasible


def examine(record, masks, p, exponent, spec, counts, examples):
    key, fmt = record["key"], record["format"]
    name = f'{key["method"]}/{key["denom"]}/{key["selector"]}/{fmt}'
    width = spec["source_block"]
    cap = spec["lhs_bytes"] * 8 // (spec["formats"][fmt] * width)
    assert cap == (8 if fmt == "u4" else 4)
    results = table(fmt)
    counts[name + "/heads"] += 1
    for case, chosen, row in zip(record["rows"], masks, p, strict=True):
        exact, original, nonzero = domains(row, exponent, width, chosen, key["method"], results)
        assert (case["domains"], case["original"], case["nonzero"]) == (exact, original, nonzero)
        narrow = chosen.count(4)
        counts[name + "/narrow_blocks"] += narrow
        counts[name + "/narrow_positions"] += sum(min(width, len(row) - i*width)
                                                  for i, fmt_code in enumerate(chosen) if fmt_code == 4)
        for policy in ("fixed", "adjacent", "gather"):
            total = validate_packets(case, chosen, policy, cap)
            counts[name + "/" + policy + "_issues"] += total
        ideal = -(-narrow // cap)
        counts[name + "/capacity_only"] += ideal
        assert ideal <= len(case["packs"]["gather"]) <= len(case["packs"]["adjacent"]) <= len(case["packs"]["fixed"])
    success = {}
    for tag, limit in (("original", None), ("row_only", 0), ("shared_rhs", spec["rhs_shift_limit"])):
        nodes, edges = build_system(record["rows"], len(masks[0]), tag, limit)
        cert = record["factor"][tag]
        result = certify_factor(nodes, edges, cert)
        success[tag] = result
        counts[name + "/" + tag] += int(result)
    assert not success["row_only"] or success["shared_rhs"]
    if success["shared_rhs"] and not success["row_only"]:
        examples.setdefault(fmt + "/rhs_enables", record)
    if not success["original"]:
        examples.setdefault(fmt + "/original_cycle", record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    output = parser.parse_args().directory
    spec, capture = (json.loads(path.read_bytes()) for path in (PROTOCOL, CAPTURE))
    saved = iter(json.loads(gzip.decompress((output / "summary.json.gz").read_bytes()))["cases"])
    counts = Counter()
    examples = {}
    settings = 0
    for key, p, exponent, masks in fixtures(spec, capture):
        for fmt in spec["formats"]:
            record = next(saved)
            assert (record["key"], record["format"]) == (key, fmt)
            examine(record, masks, p, exponent, spec, counts, examples)
            settings += 1
    assert next(saved, None) is None
    report = dict(settings=settings, counts=counts, examples=examples)
    (output / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "examples"}), flush=True)


if __name__ == "__main__":
    main()
