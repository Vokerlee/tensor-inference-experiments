"""Verify maximum-ratio certificates directly on the original event graph."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path

from audit_conv_lend_period_witness import periodic_input
from conv_credit_cycle_bound import ARCHIVE, PROTOCOL, ROOT, controls, key, witness_summary


def audit(program, spec, ticks, certificate):
    nodes = periodic_input(program, spec["tile_count"], spec["tiles_per_input_pattern"])
    lengths = [ticks if kind in ("F", "R") else duration for kind, duration, _ in nodes]
    cap = Fraction(*certificate["relaxed"])
    potentials = certificate["potential"]
    assert len(potentials) == len(nodes)
    zero = [[] for _ in nodes]
    delayed = defaultdict(set)
    allowed = set()
    for head, (_, _, incoming) in enumerate(nodes):
        for src, generation, lag in incoming:
            work = lengths[src] + lag
            edge = (src, head, work, generation)
            allowed.add(edge)
            assert generation * cap.numerator + potentials[head] - potentials[src] >= work * cap.denominator
            if generation:
                delayed[src].add((head, generation))
            else:
                zero[src].append(head)
    route = [tuple(row) for row in certificate["cycle"]]
    assert route and all(edge in allowed for edge in route)
    for i, (_, target, _, _) in enumerate(route):
        assert target == route[(i + 1) % len(route)][0]
    periods = sum(delay for _, _, _, delay in route)
    assert periods > 0
    assert Fraction(sum(weight for _, _, weight, _ in route), periods) == cap

    anchors = {target for edges in delayed.values() for target, _ in edges}
    compact = 0
    for seed in anchors:
        reachable, stack = {seed}, [seed]
        destinations = set()
        while stack:
            current = stack.pop()
            destinations.update(delayed.get(current, ()))
            for other in zero[current]:
                if other not in reachable:
                    reachable.add(other)
                    stack.append(other)
        compact += len(destinations)
    assert certificate["size"] == [len(nodes), len(allowed), len(anchors), compact]
    link = sum(time for time, (kind, _, _) in zip(lengths, nodes, strict=True) if kind in ("F", "R"))
    assert link == certificate["shared_work"]
    return max(link, cap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    spec = json.loads(raw)
    periodic_path = ROOT / spec["periodic_protocol"]
    periodic = json.loads(periodic_path.read_bytes())
    witnesses = witness_summary(periodic_path)
    report = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(raw).hexdigest()
    assert report["prior_sha256"] == sha256(ARCHIVE.read_bytes()).hexdigest()
    totals, placements = Counter(), defaultdict(dict)
    cycles, edges = 0, 0
    for (setup, program, _), case in zip(controls(spec), report["cases"], strict=True):
        assert case["setup"] == list(setup)
        lower = audit(program, spec, periodic["token_ticks"], case["certificate"])
        workload = key(setup)
        assert set(case["replayed"]) == set(witnesses[workload])
        for calendar, (period, work) in witnesses[workload].items():
            observation = case["replayed"][calendar]
            assert period == Fraction(*observation["warm_period"])
            assert work == Fraction(*observation["work"])
            assert work <= Fraction(*observation["lower"]) == lower <= period
            totals["periods_tighter_than_work"] += work < lower
            totals["periods_proven_optimal"] += lower == period
            placements[workload[:-1], calendar][workload[-1]] = lower, period
        cycles += 1
        edges += case["certificate"]["size"][1]
    outer = inner = 0
    for paths in placements.values():
        minimum_external, attained_external = paths["external"]
        minimum_local, attained_local = paths["local"]
        outer += attained_external < minimum_local
        inner += attained_local < minimum_external
    totals.update(external_faster=outer, local_faster=inner, overlap=len(placements) - outer - inner)
    assert report["totals"] == totals
    counts = {"certified_relaxed_graphs": cycles, "checked_original_edges": edges, "placement_pairs": len(placements)}
    result = {"counts": counts, "totals": totals}
    (target / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
