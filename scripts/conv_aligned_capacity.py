"""Synthesize finite result and converter credits from periodic cycle cuts."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from conv_credit_cycle_bound import ROOT, controls, cycle_certificate, encode, periodic_edges
from conv_credit_deletion import BASELINE, EDGE_GROUPS, baseline
from conv_lend_link_slots import evaluate
from conv_lend_period_witness import find
from conv_link_event_program import compile_stream
from conv_supported_release_service import loaded


PROTOCOL = ROOT / "data/conv-aligned-capacity-20261216/protocol.json"
RESULT, CONVERTER = 2, 4
RESULT_SLOT_BYTES = 512


def grid(spec):
    pairs = product(range(spec["max_pattern_increments"] + 1), repeat=2)
    return sorted(pairs, key=lambda pair: (sum(pair), pair))


def load_inputs(raw):
    spec = json.loads(raw)
    parent_spec = (ROOT / spec["credit_protocol"]).read_bytes()
    bound, prior = json.loads(parent_spec), baseline()
    assert prior["protocol_sha256"] == sha256(parent_spec).hexdigest()
    timing = json.loads((ROOT / bound["periodic_protocol"]).read_bytes())
    model = json.loads((ROOT / bound["link_protocol"]).read_bytes())
    supported = json.loads((ROOT / model["supported_protocol"]).read_bytes())
    groups, _ = loaded(supported)
    source = {(tuple(tuple(row["key"]) for row in group), group[0]["family"]): group for group in groups}
    return spec, bound, prior, timing, model, source


def cycle_cut(route, labels):
    total, delay, result, converter = 0, 0, 0, 0
    for (u, v, weight, gap) in route:
        total += weight
        delay += gap
        result += labels[u, v] == RESULT
        converter += labels[u, v] == CONVERTER
    return total, delay, result, converter


def violates(cut, pair, target):
    work, delay, result, converter = cut
    return work > target * (delay + result * pair[0] + converter * pair[1])


def synthesize(events, edges, prior, work, target, pairs):
    labels = {(u, v): EDGE_GROUPS.get((events[u].kind, events[v].kind), 0) for u, v, _, _ in edges}
    routes = [[tuple(edge) for edge in prior["cycle"]]]
    cuts = [cycle_cut(routes[0], labels)]
    frontier, attempts = [], []
    for pair in pairs:
        if any(r <= pair[0] and c <= pair[1] for r, c in frontier):
            attempts.append({"point": pair, "dominated": True})
            continue
        blocking = next((index for index, cut in enumerate(cuts) if violates(cut, pair, target)), None)
        if blocking is not None:
            attempts.append({"point": pair, "blocked_by": blocking})
            continue
        increase = {RESULT: pair[0], CONVERTER: pair[1]}
        shifted = [(u, v, weight, delay + increase.get(labels[u, v], 0)) for u, v, weight, delay in edges]
        ratio, cycle, times, _ = cycle_certificate(shifted, len(events))
        if max(work, ratio) <= target:
            frontier.append(pair)
            attempts.append({"point": pair, "ratio": encode(ratio), "potential": times, "cycle": cycle})
        else:
            assert ratio > target >= work
            route = [(u, v, weight, delay - increase.get(labels[u, v], 0)) for u, v, weight, delay in cycle]
            constraint = cycle_cut(route, labels)
            assert violates(constraint, pair, target)
            routes.append(route)
            cuts.append(constraint)
            attempts.append({"point": pair, "blocked_by": len(cuts) - 1})
    return routes, attempts


def capacity(setup, unit, point):
    _, _, rate, bytes_before, _ = setup
    results, casts = unit
    latency, interval, slots, issue, prepare, invert = rate
    return bytes_before + RESULT_SLOT_BYTES * results * point[0], (latency, interval, slots + casts * point[1],
                                                                 issue, prepare, invert)


def replay(setup, unit, row, source, model, timing):
    keys, family, _, _, mode = setup
    group = source[tuple(map(tuple, keys)), family]
    reserved_bytes, rate = capacity(setup, unit, row["point"])
    program = compile_stream(group, mode, timing["tile_count"], reserved_bytes, rate, model)
    results = {}
    for calendar in timing["calendars"]:
        completed, _, _ = evaluate(program, calendar, timing["token_ticks"], lending=True)
        results[calendar] = find(program, completed, timing, calendar)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target_dir = parser.parse_args().output
    raw = PROTOCOL.read_bytes()
    spec, bound, prior, timing, model, source = load_inputs(raw)
    counts = Counter()
    rows = []
    for (setup, program, _), old in zip(controls(bound), prior["cases"], strict=True):
        assert list(setup) == old["setup"]
        counts["cases"] += 1
        work, relaxed = Fraction(*old["replayed"]["FR"]["work"]), Fraction(*old["certificate"]["relaxed"])
        if relaxed <= work:
            rows.append({"setup": list(setup), "at_work_floor": True})
            counts["at_work_floor"] += 1
            continue
        pattern = bound["tiles_per_input_pattern"]
        events, _, edges = periodic_edges(program, pattern, timing["token_ticks"])
        begin = program.tile_boundaries[-pattern - 1]
        unit = (sum(gate >= begin for gate, _ in program.arena_leases),
                sum(event.kind == "cast_launch" for event in events))
        target = work + (relaxed - work) * Fraction(*spec["target_gap_fraction"])
        cycles, attempts = synthesize(events, edges, old["certificate"], work, target, grid(spec))
        for attempt in attempts:
            if "ratio" in attempt:
                attempt["replay"] = replay(setup, unit, attempt, source, model, timing)
                counts["minimal_allocations"] += 1
        counts["grid_points"] += len(attempts)
        counts["cycle_cuts"] += len(cycles)
        rows.append({"setup": list(setup), "unit": unit, "target": encode(target),
                     "cycles": cycles, "attempts": attempts})
    report = {"protocol_sha256": sha256(raw).hexdigest(), "baseline_sha256": sha256(BASELINE.read_bytes()).hexdigest(),
              "counts": counts, "cases": rows}
    target_dir.mkdir(parents=True, exist_ok=False)
    (target_dir / "summary.json.gz").write_bytes(gzip.compress(json.dumps(report, sort_keys=True).encode(), mtime=0))
    print(json.dumps(counts, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
