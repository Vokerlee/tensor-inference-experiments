"""Verify credit deletion thresholds and the exact changed cycle ratios."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from audit_conv_lend_period_witness import periodic_input
from conv_credit_deletion import BASELINE, baseline
from conv_credit_cycle_bound import PROTOCOL, ROOT, controls


def memory_dependency(parent, child):
    match child:
        case "read" if parent == "matrix":
            return 1
        case "reserve" if parent in ("R", "vector"):
            return 2
        case "cast_launch" if parent == "cast_commit":
            return 4
        case "input_ready" if parent == "issue_start":
            return 8
        case "issue_start" if parent in ("R", "local_plane"):
            return 16
        case _:
            return 0


def candidate_graph(program, spec, ticks):
    nodes = periodic_input(program, spec["tile_count"], spec["tiles_per_input_pattern"])
    duration = [ticks if kind in ("F", "R") else elapsed for kind, elapsed, _ in nodes]
    return {
        (parent, child, duration[parent] + lag, repeat): memory_dependency(nodes[parent][0], kind)
        for child, (kind, _, incoming) in enumerate(nodes)
        for parent, repeat, lag in incoming
    }, len(nodes), sum(duration[i] for i, (kind, _, _) in enumerate(nodes) if kind in ("F", "R"))


def certify(graph, size, cycle, times, ratio):
    assert len(times) == size
    tight = {}
    for (u, v, weight, delay), group in graph.items():
        slack = (times[v] - times[u] + delay * ratio.numerator) - weight * ratio.denominator
        assert slack >= 0
        if slack == 0:
            tight[u, v, weight, delay] = group
    route = [tuple(edge) for edge in cycle]
    assert route and all(edge in tight for edge in route)
    assert [edge[1] for edge in route] == [edge[0] for edge in route[1:] + route[:1]]
    recurrence = sum(edge[3] for edge in route)
    assert recurrence > 0
    assert sum(edge[2] for edge in route) == recurrence * ratio
    return tight


def has_closed_walk(tight, size, removed):
    # Peel sinks rather than sources. Only vertices with infinite forward
    # paths, including those reaching surviving cycles, stay in the graph.
    parents = [[] for _ in range(size)]
    outdegree = [0] * size
    for (u, v, _, _), group in tight.items():
        if group not in removed:
            parents[v].append(u)
            outdegree[u] += 1
    stack = [i for i in range(size) if outdegree[i] == 0]
    peeled = 0
    while stack:
        sink = stack.pop()
        peeled += 1
        for parent in parents[sink]:
            outdegree[parent] -= 1
            if outdegree[parent] == 0:
                stack.append(parent)
    return peeled != size


def verify_case(program, spec, ticks, record, parent):
    graph, size, link = candidate_graph(program, spec, ticks)
    prior = parent["certificate"]
    ratio = Fraction(*prior["relaxed"])
    assert link == prior["shared_work"]
    baseline_tight = certify(graph, size, prior["cycle"], prior["potential"], ratio)
    families = (1, 2, 4, 8, 16)
    counts = Counter(graph.values())
    assert record["group_edges"] == [counts[group] for group in families]
    assert len(baseline_tight) == record["tight_edges"]
    assert has_closed_walk(baseline_tight, size, ())
    cuts, minima = [], []
    for count in range(1, len(families) + 1):
        for removed in combinations(families, count):
            if has_closed_walk(baseline_tight, size, removed):
                continue
            cuts.append(sum(removed))
            if not any(set(previous) <= set(removed) for previous in minima):
                minima.append(removed)
    assert sorted(cuts) == record["cut_masks"]
    assert sorted(map(sum, minima)) == record["minimal_masks"]
    assert (bool(cuts) and ratio <= link) == record["link_hides_change"]
    checked = {str(sum(values)) for values in minima}
    if cuts:
        checked.add("31")
    assert checked == record["quantified"].keys()
    checked_edges = len(graph)
    for key, witness in record["quantified"].items():
        surviving = {edge: group for edge, group in graph.items() if not (group & int(key))}
        new_ratio = Fraction(*witness["ratio"])
        assert new_ratio < ratio
        certify(surviving, size, witness["cycle"], witness["potential"], new_ratio)
        checked_edges += len(surviving)
    all_deleted = Fraction(*record["quantified"]["31"]["ratio"]) if cuts else ratio
    return checked_edges, max(link, ratio), max(link, all_deleted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    directory = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    spec, parent = json.loads(raw), baseline()
    assert sha256(raw).hexdigest() == parent["protocol_sha256"]
    token_ticks = json.loads((ROOT / spec["periodic_protocol"]).read_bytes())["token_ticks"]
    report = json.loads(gzip.decompress((directory / "summary.json.gz").read_bytes()))
    assert report["groups"] == ["raw_source", "result_arena", "converter", "prepared_lhs", "pending_return"]
    assert report["baseline_sha256"] == sha256(BASELINE.read_bytes()).hexdigest()
    counts = Counter()
    per_mode = {mode: Counter() for mode in spec["modes"]}
    totals = Counter()
    for (setup, program, _), record, prior in zip(controls(spec), report["cases"], parent["cases"], strict=True):
        assert list(setup) == record["setup"] == prior["setup"]
        edges, lower, after = verify_case(program, spec, token_ticks, record, prior)
        mode = per_mode[setup[-1]]
        counts["cases"] += 1
        counts["deletion_sets"] += 32
        counts["original_edge_checks"] += edges
        totals["all_relaxed_drop"] += bool(record["cut_masks"])
        totals["joint_minimal_masks"] += sum(mask.bit_count() > 1 for mask in record["minimal_masks"])
        totals["link_hides_change"] += record["link_hides_change"]
        totals["quantified"] += len(record["quantified"])
        mode["cases"] += 1
        mode["effective_drop"] += after < lower
        mode["joint_only"] += after < lower and all(mask.bit_count() > 1 for mask in record["minimal_masks"])
        for mask in record["minimal_masks"]:
            mode[f"minimal_{mask}"] += 1
    assert report["counts"] == dict(totals, cases=counts["cases"])
    result = {"counts": counts, "totals": totals, "per_mode": per_mode}
    (directory / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
