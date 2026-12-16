"""Certify a convolution period bound after relaxing shared-link exclusion."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from conv_lend_link_slots import ROOT, controls


PROTOCOL = ROOT / "data/conv-credit-cycle-bound-20261216/protocol.json"
ARCHIVE = ROOT / "reports/statistics/2026-12-16-conv-lend-period-witness/evidence.zip"


def periodic_edges(program, pattern, ticks):
    first, end = program.tile_boundaries[-pattern - 1], program.tile_boundaries[-1]
    size = end - first
    boundary = program.tile_boundaries[-2 * pattern - 1]
    assert first - boundary == size
    events = program.events[first:end]
    durations = [ticks if event.kind in ("F", "R") else event.duration for event in events]
    edges = []
    for offset, event in enumerate(events):
        prior = program.events[boundary + offset]
        assert prior.kind == event.kind and prior.duration == event.duration
        assert tuple((parent + size, lag) for parent, lag in prior.parents) == event.parents
        for parent, lag in event.parents:
            wrap, src = divmod(parent - first, size)
            assert wrap < 0 or src < offset
            edges.append((src, offset, durations[src] + lag, -wrap))
    return events, durations, edges


def has_slack(e, times, ratio):
    u, v, weight, delay = e
    return times[v] >= times[u] + weight * ratio.denominator - delay * ratio.numerator


def compress(edges, size):
    zero = [[] for _ in range(size)]
    delayed = []
    for i, (src, dst, weight, lag) in enumerate(edges):
        if lag:
            delayed.append((i, src, dst, weight, lag))
        else:
            zero[src].append((i, dst, weight))
    heads = sorted({target for _, _, target, _, _ in delayed})
    labels = {node: i for i, node in enumerate(heads)}
    compact, routes = [], []
    for begin in heads:
        weight = [None] * size
        predecessor = [None] * size
        weight[begin] = 0
        for node in range(begin, size):
            if weight[node] is None:
                continue
            for edge, head, cost in zero[node]:
                candidate = weight[node] + cost
                if weight[head] is None or candidate > weight[head]:
                    weight[head] = candidate
                    predecessor[head] = edge
        unique = {}
        for last, tail, target, cost, delay in delayed:
            if weight[tail] is None:
                continue
            candidate = weight[tail] + cost
            key = labels[target], delay
            if key not in unique or unique[key][0] < candidate:
                unique[key] = candidate, last
        for (target, delay), (cost, last) in sorted(unique.items()):
            compact.append((labels[begin], target, cost, delay))
            path = [last]
            tail = edges[last][0]
            while tail != begin:
                last = predecessor[tail]
                path.append(last)
                tail = edges[last][0]
            routes.append(tuple(reversed(path)))
    return heads, compact, routes, zero


def cycle_values(path, edges):
    return Fraction(sum(edges[index][2] for index in path), sum(edges[index][3] for index in path))


def split_cycles(path, edges):
    positions = {edges[path[0]][0]: 0}
    kept = []
    for index in path:
        node = edges[index][1]
        kept.append(index)
        if node in positions:
            start = positions[node]
            yield kept[start:]
            for used in kept[start:-1]:
                positions.pop(edges[used][1])
            del kept[start:]
        else:
            positions[node] = len(kept)


def max_cycle(edges, size):
    ratio, witness = Fraction(0), []
    while True:
        distances = [0] * size
        history = []
        weights = [weight * ratio.denominator - delay * ratio.numerator for _, _, weight, delay in edges]
        for _ in range(size):
            extending = distances.copy()
            incoming = [None] * size
            for index, (src, dst, _, _) in enumerate(edges):
                candidate = distances[src] + weights[index]
                if candidate > extending[dst]:
                    extending[dst] = candidate
                    incoming[dst] = index
            if distances == extending:
                assert witness
                return ratio, witness, distances
            history.append(incoming)
            distances = extending
        endpoint = next(i for i, edge in enumerate(history[-1]) if edge is not None)
        path = []
        for incoming in reversed(history):
            pred = incoming[endpoint]
            if pred is not None:
                path.append(pred)
                endpoint = edges[pred][0]
        assert len(path) == size
        witness = max(split_cycles(list(reversed(path)), edges), key=lambda cycle: cycle_values(cycle, edges))
        improved = cycle_values(witness, edges)
        assert improved > ratio
        ratio = improved


def classify(events, cycle):
    categories = {(events[src].kind, events[dst].kind) for src, dst, _, _ in cycle}
    labels = []
    if categories & {("R", "reserve"), ("vector", "reserve")}:
        labels.append("result")
    if categories & {("matrix", "read"), ("prepared_write", "read")}:
        labels.append("source")
    if ("matrix", "transform") in categories:
        labels.append("prepared")
    if ("cast_commit", "cast_launch") in categories:
        labels.append("converter")
    if ("issue_start", "input_ready") in categories:
        labels.append("lhs")
    if categories & {("R", "issue_start"), ("local_plane", "issue_start")}:
        labels.append("return")
    return labels or ["server"]


def cycle_certificate(edges, size):
    heads, compact, routes, zero = compress(edges, size)
    ratio, lower, boundary_times = max_cycle(compact, len(heads))
    cycle = [edges[index] for edge in lower for index in routes[edge]]
    # Removing a credit can create paths that start outside the boundary
    # graph. Their total unadjusted weight cannot lift a boundary from zero.
    times = [-sum(edge[2] for edge in edges) * ratio.denominator] * size
    for index, value in zip(heads, boundary_times, strict=True):
        times[index] = value
    for src, row in enumerate(zero):
        for _, dst, weight in row:
            times[dst] = max(times[dst], times[src] + weight * ratio.denominator)
    assert cycle and all(left[1] == right[0] for left, right in zip(cycle, cycle[1:] + cycle[:1], strict=True))
    assert sum(edge[2] for edge in cycle) == ratio * sum(edge[3] for edge in cycle)
    assert all(has_slack(edge, times, ratio) for edge in edges)
    return ratio, cycle, times, [size, len(edges), len(heads), len(compact)]


def solve(program, pattern, ticks):
    events, durations, edges = periodic_edges(program, pattern, ticks)
    ratio, cycle, times, size = cycle_certificate(edges, len(events))
    total_link = sum(duration for event, duration in zip(events, durations, strict=True) if event.kind in ("F", "R"))
    return {"relaxed": [ratio.numerator, ratio.denominator], "shared_work": total_link,
            "cycle": cycle, "potential": times, "cycle_leases": classify(events, cycle), "size": size}


def key(setup):
    cohort, family, rate, capacity, mode = setup
    return tuple(map(tuple, cohort)), family, tuple(rate), capacity, mode


def witness_summary(periodic_path):
    with ZipFile(ARCHIVE) as archive:
        raw = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    assert raw["protocol_sha256"] == sha256(periodic_path.read_bytes()).hexdigest()
    result = defaultdict(dict)
    for case in raw["cases"]:
        certificate = case["certificate"]
        assert certificate is not None
        result[key(case["setup"])][case["calendar"]] = (Fraction(certificate["period"], certificate["patterns"]),
                                                         Fraction(certificate["floor"], certificate["patterns"]))
    return result


def encode(value):
    value = Fraction(value)
    return [value.numerator, value.denominator]


def placement_bounds(cases):
    pairings = defaultdict(dict)
    for record in cases:
        workload = key(record["setup"])
        for calendar, result in record["replayed"].items():
            pairings[workload[:-1], calendar][workload[-1]] = result
    result = Counter(external_faster=0, local_faster=0, overlap=0)
    for paths in pairings.values():
        outer, inner = paths["external"], paths["local"]
        if Fraction(*outer["warm_period"]) < Fraction(*inner["lower"]):
            result["external_faster"] += 1
        elif Fraction(*inner["warm_period"]) < Fraction(*outer["lower"]):
            result["local_faster"] += 1
        else:
            result["overlap"] += 1
    return result


def compare(raw):
    protocol = json.loads(raw)
    periodic_path = ROOT / protocol["periodic_protocol"]
    periodic = json.loads(periodic_path.read_bytes())
    witnesses = witness_summary(periodic_path)
    cases, totals = [], Counter()
    for setup, program, _ in controls(protocol):
        bound = solve(program, protocol["tiles_per_input_pattern"], periodic["token_ticks"])
        exact = max(Fraction(*bound["relaxed"]), bound["shared_work"])
        rows = {}
        for mode, (period, work) in witnesses[key(setup)].items():
            assert work <= exact <= period
            totals["periods_tighter_than_work"] += work < exact
            totals["periods_proven_optimal"] += exact == period
            rows[mode] = {"warm_period": encode(period), "work": encode(work), "lower": encode(exact)}
        cases.append({"setup": list(setup), "certificate": bound, "replayed": rows})
    totals.update(placement_bounds(cases))
    return {"protocol_sha256": sha256(raw).hexdigest(), "prior_sha256": sha256(ARCHIVE.read_bytes()).hexdigest(),
            "cases": cases, "totals": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(PROTOCOL.read_bytes())
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(json.dumps(report, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"graphs": len(report["cases"]), "totals": report["totals"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
