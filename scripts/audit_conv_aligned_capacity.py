"""Recompile the capacity grid and verify cycle cuts and attainable periods."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path

from audit_conv_credit_deletion import candidate_graph, certify
from audit_conv_lend_period_witness import check as verify_lending
from conv_aligned_capacity import PROTOCOL, load_inputs
from conv_credit_cycle_bound import controls
from conv_credit_deletion import BASELINE
from conv_link_event_program import compile_stream


def verify_case(program, setup, case, archived, limits, source, model, timing, spec, counts):
    work = Fraction(*archived["replayed"]["FR"]["work"])
    old_ratio = Fraction(*archived["certificate"]["relaxed"])
    if old_ratio <= work:
        assert case == {"setup": list(setup), "at_work_floor": True}
        counts["at_work_floor"] += 1
        return Counter()

    pattern = limits["tiles_per_input_pattern"]
    original, size, link = candidate_graph(program, limits, timing["token_ticks"])
    assert link == archived["certificate"]["shared_work"] <= work
    _, _, rate, result_bytes, mode = setup
    group = source[tuple(map(tuple, setup[0])), setup[1]]
    left = program.tile_boundaries[-pattern - 1]
    original_events = program.events[left:]
    commits = sum(event.kind == "cast_commit" for event in original_events)
    reserves = sum(event.kind == "reserve" for event in original_events)
    assert case["unit"] == [reserves * (1 if mode == "direct" else 20), commits]
    target = Fraction(*case["target"])
    assert target == work + Fraction(*spec["target_gap_fraction"]) * (old_ratio - work)
    cuts = [[tuple(edge) for edge in route] for route in case["cycles"]]
    counts["cycle_cuts"] += len(cuts)
    for route in cuts:
        assert route and all(edge in original for edge in route)
        assert all(edge[1] == route[(i + 1) % len(route)][0] for i, edge in enumerate(route))
    n = spec["max_pattern_increments"] + 1
    ordered = sorted(((r, c) for r in range(n) for c in range(n)), key=lambda pair: (sum(pair), pair))
    amount, conversion_slots = case["unit"]
    variants = []
    bounds = Counter()
    hit = set()
    for (r, c), attempt in zip(ordered, case["attempts"], strict=True):
        counts["grid_points"] += 1
        assert [r, c] == attempt["point"]
        converter = list(rate)
        converter[2] += c * conversion_slots
        budget = result_bytes + 512 * r * amount
        rebuilt = compile_stream(group, mode, timing["tile_count"], budget, converter, model)
        active, num_events, shared_work = candidate_graph(
            rebuilt, dict(limits, tile_count=timing["tile_count"]), timing["token_ticks"],
        )
        expected = {}
        for (u, v, duration, delay), role in original.items():
            shift = r if role == 2 else c if role == 4 else 0
            expected[u, v, duration, delay + shift] = role
        assert active == expected and size == num_events and link == shared_work
        counts["verified_periodic_arcs"] += len(active)
        dominated = any(x <= r and y <= c for x, y in variants)
        if "blocked_by" in attempt:
            assert not dominated and set(attempt) == {"point", "blocked_by"}
            route = cuts[attempt["blocked_by"]]
            verified_delays = []
            for u, v, duration, delay in route:
                role = original[u, v, duration, delay]
                found = delay + (r if role == 2 else c if role == 4 else 0)
                assert (u, v, duration, found) in active
                verified_delays.append(found)
            assert sum(verified_delays) > 0
            assert sum(edge[2] for edge in route) > target * sum(verified_delays)
            if all(original[edge] not in (2, 4) for edge in route):
                bounds["blocked_without_adjustable_credit"] = 1
        elif "dominated" in attempt:
            assert dominated and attempt["dominated"] and set(attempt) == {"point", "dominated"}
        else:
            assert not dominated
            variants.append((r, c))
            counts["minimal_allocations"] += 1
            ratio = Fraction(*attempt["ratio"])
            certify(active, size, attempt["cycle"], attempt["potential"], ratio)
            assert max(link, ratio) <= target
            assert set(attempt["replay"]) == set(timing["calendars"])
            for calendar, witness in attempt["replay"].items():
                counts["replays"] += 1
                if witness is None:
                    continue
                counts["verified_repeating_events"] += verify_lending(rebuilt, witness, timing, calendar)
                bounds["verified_replays"] += 1
                attained = Fraction(witness["period"], witness["patterns"])
                baseline_period = Fraction(*archived["replayed"][calendar]["warm_period"])
                assert attained >= max(link, ratio)
                bounds["faster_replays"] += attained < baseline_period
                bounds["slower_replays"] += attained > baseline_period
                bounds["at_target_replays"] += attained <= target
                if attained <= target:
                    hit.add(calendar)
    bounds["reaches_relaxed_target"] += bool(variants)
    bounds["reaches_attainable_target"] += bool(hit)
    bounds["calendar_targets"] += len(hit)
    return bounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    directory = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    spec, limits, parent, timing, model, source = load_inputs(raw)
    report = json.loads(gzip.decompress((directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(raw).hexdigest()
    assert report["baseline_sha256"] == sha256(BASELINE.read_bytes()).hexdigest()
    counts = Counter()
    modes = {mode: Counter() for mode in limits["modes"]}
    for (setup, program, _), case, archived in zip(controls(limits), report["cases"], parent["cases"], strict=True):
        assert list(setup) == archived["setup"] == case["setup"]
        counts["cases"] += 1
        modes[setup[-1]].update(verify_case(program, setup, case, archived, limits, source, model, timing, spec, counts))
    assert all(value == counts[key] for key, value in report["counts"].items())
    result = {"counts": counts, "totals": dict(sum(modes.values(), Counter())), "per_mode": modes}
    (directory / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
