"""Verify observation order, read-ahead leases and upstream cadence."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

from audit_conv_credit_deletion import certify as certify_timing
from audit_conv_lend_period_witness import check as verify_lending
from audit_gemm_rms_periodic import spectrum
from audit_streamed_rms_receiver import linear, residual_branch, residual_inputs
from conv_shared_join import cohort_inputs
from gemm_rms_observation_order import PROTOCOL, ROOT, load_inputs
from gemm_rms_periodic_program import compile_stream
from gemm_rms_wide_observation import PAIRS


LOGICAL = tuple(range(4))


def admissions(tiles, epsilon_unit, k, previous, counts):
    beta = Fraction(4 * k * k - 1, 4 * k**4)
    epsilon = beta * epsilon_unit * sum(len(tile["center"]) for tile in tiles)
    credits = [beta * sum(min(a * a, b * b) for a, b in tile["reference"] if a * b > 0) for tile in tiles]
    errors = [sum(max(a * a, b * b) for a, b in tile["bounds"][4]) for tile in tiles]
    rank = {pair: i for i, pair in enumerate(PAIRS)}
    moved = {}
    scans = []
    fixed, terminal = [], []
    for index, (narrow, observed) in enumerate(PAIRS):
        used = {tile for tile in LOGICAL if narrow & (1 << tile)}
        seen = {tile for tile in LOGICAL if observed & (1 << tile)}
        demands = {i: (errors[i] if i in used else 0) - (credits[i] if i in seen else 0) for i in LOGICAL}
        if sum(demands.values()) > epsilon:
            continue
        terminal.append(index)
        feasible = 0
        for order in permutations(LOGICAL):
            counts["checked_permutations"] += 1
            if any(sum(demands[j] for j in order[:i]) > epsilon for i in range(1, 5)):
                continue
            feasible += 1
            if order == LOGICAL:
                fixed.append(index)
            row = (sum((j in used) << i for i, j in enumerate(order)),
                   sum((j in seen) << i for i, j in enumerate(order)))
            moved.setdefault(rank[row], list(order))
        assert feasible
        for advanced in range(1, 16):
            earlier = {tile for tile in LOGICAL if advanced & (1 << tile)}
            if not earlier <= seen - used:
                continue
            counts["checked_scan_choices"] += 1
            safe = all(
                sum(errors[j] for j in used if j <= i) <=
                epsilon + sum(credits[j] for j in seen if j <= i or j in earlier)
                for i in LOGICAL
            )
            if safe:
                scans.append([narrow, observed, advanced])
    assert previous["allowed"]["prefix"] == fixed and previous["allowed"]["terminal"] == terminal
    return dict(fixed=fixed, reordered=[[i, order] for i, order in sorted(moved.items())], scans=scans)


def check_scan_leases(program, slots, expected, fee):
    events = program.events
    begin = program.tile_boundaries[-3]
    history = []
    earlier_read = None
    for start, stop in zip(program.tile_boundaries[-3:-1], program.tile_boundaries[-2:], strict=True):
        reads = [i for i in range(start, stop) if events[i].kind in ("read", "scan_read")]
        assert len(reads) == 4 + expected.bit_count()
        assert all(events[i].kind == "scan_read" for i in reads[:-4])
        assert all(events[i].kind == "read" for i in reads[-4:])
        for index, next_read in zip(reads, reads[1:] + [stop], strict=True):
            if earlier_read is not None:
                assert (earlier_read, 0) in events[index].parents
            earlier_read = index
            if len(history) >= slots:
                assert (history[-slots], 0) in events[index].parents
            assert index >= begin
            if events[index].kind == "scan_read":
                probe = events[index + 1]
                assert probe.kind == "observe" and probe.duration == fee
                assert (index, 0) in probe.parents
                history.append(index + 1)
            else:
                history.append(max(j for j in range(index, next_read) if events[j].kind == "matrix"))


def check_hardware(spec, parent, old, updated, actions, counts):
    for base, new in zip(old["hardware"], updated, strict=True):
        state = base["setting"]
        assert new["setting"] == state and new["fee"] == base["fee"]
        timing = dict(parent, service=dict(parent["service"], observation=base["fee"]))
        replay = timing["replay"]
        for (mask, observed, early), row in zip(actions, new["scans"], strict=True):
            assert (mask, observed, early) == (row["mask"], row["observed"], row["early"])
            program = compile_stream(mask, state, replay["tile_count"], timing, observed, early)
            check_scan_leases(program, timing["service"]["input_slots"], early, base["fee"])
            graph, size, link = spectrum(program, replay)
            ratio = Fraction(*row["ratio"])
            certify_timing(graph, size, row["cycle"], row["potential"], ratio)
            counts["checked_timing_graphs"] += 1
            counts["checked_original_arcs"] += len(graph)
            assert link == row["link"] and set(row["witness"]) == set(replay["calendars"])
            for calendar, value in row["witness"].items():
                if value is not None:
                    assert Fraction(value["period"], value["patterns"]) >= max(link, ratio)
                    counts["attained_scan_schedules"] += 1
                    counts["checked_scan_events"] += verify_lending(program, value, replay, calendar)


def observations_at_source(row, schedule, order, state, timing):
    early = row.get("early", 0)
    plan = compile_stream(row["mask"], state, 1, timing, row["observed"], early)
    length = len(plan.events)
    scans = iter(tile for tile in LOGICAL if early & (1 << tile))
    regular = iter(order)
    read_steps = []
    for i, event in enumerate(plan.events):
        if event.kind == "scan_read":
            read_steps.append((next(scans), i, event.duration))
        elif event.kind == "read":
            read_steps.append((next(regular), i, event.duration))
    assert next(scans, None) is None and next(regular, None) is None
    admissions, returns = [], []
    for group in range(schedule["patterns"]):
        demands = [None] * 4
        releases = []
        for tile, event, duration in read_steps:
            start = schedule["starts"][group * length + event]
            demands[tile] = start if demands[tile] is None else min(demands[tile], start)
            releases.append(start + duration)
        admissions.append(demands)
        returns.append(max(releases))
    return admissions, returns


def feasible_producer(deadlines, releases, period, backing, cadence):
    phases = len(deadlines)
    if cadence * 4 * phases > period:
        return False
    completion = None
    for group in range(-2 * phases, phases):
        copy, phase = divmod(group - backing, phases)
        free = releases[phase] + copy * period
        completion = free if completion is None else max(completion, free)
        for tile in LOGICAL:
            completion += cadence
            if group >= 0 and completion > deadlines[group][tile]:
                return False
    return True


def check_source(record, witness, chosen, order, state, timing, depths, counts):
    needs, frees = observations_at_source(chosen, witness, order, state, timing)
    assert set(record) == set(map(str, depths))
    caps = []
    for depth in depths:
        claim = record[str(depth)]
        counts["checked_producer_frontiers"] += 1
        if claim is None:
            assert not feasible_producer(needs, frees, witness["period"], depth, Fraction(0))
            caps.append(None)
        else:
            bound = Fraction(*claim)
            assert bound >= 0
            assert feasible_producer(needs, frees, witness["period"], depth, bound)
            # All cut ratios have bounded denominators. A smaller step
            # than the gap between distinct rationals checks maximality.
            max_denominator = 4 * len(needs)
            step = Fraction(1, 1 + max_denominator * bound.denominator)
            assert not feasible_producer(needs, frees, witness["period"], depth, bound + step)
            caps.append(bound)
    return caps


def verify_optimum(result, choices, calendar, state, timing, depths, counts):
    lower = min(max(row["link"], Fraction(*row["ratio"])) for row, _ in choices)
    assert lower == Fraction(*result["lower"])
    winners = []
    for row, order in choices:
        witness = row["witness"][calendar]
        if witness is None:
            continue
        value = Fraction(witness["period"], witness["patterns"])
        early = row.get("early", 0)
        action = (row["mask"], row["observed"], early, tuple(order))
        distance = early.bit_count() + (tuple(order) != LOGICAL)
        winners.append(((value, distance, action), witness, row))
    if not winners:
        assert result["attained"] is None and result["action"] is None and result["source"] is None
        return lower, None
    (period, _, action), witness, row = min(winners, key=lambda x: x[0])
    assert period == Fraction(*result["attained"])
    assert list(action[:3]) + [list(action[-1])] == result["action"]
    check_source(result["source"], witness, row, action[-1], state, timing, depths, counts)
    return lower, period


def verify_menus(archived, reference, old, new, parent, depths, counts):
    menu = archived["menus"]
    stats = Counter()
    for prior, changed, layer, baseline in zip(old, new, archived["timing"], reference["periods"], strict=True):
        old_rows = prior["rows"]
        fixed = [(old_rows[i], LOGICAL) for i in menu["fixed"]]
        scans = {(x["mask"], x["observed"], x["early"]): x for x in changed["scans"]}
        policies = {
            "fixed": fixed,
            "reordered": [(old_rows[i], order) for i, order in menu["reordered"]],
            "read_ahead": fixed + [(scans[tuple(action)], LOGICAL) for action in menu["scans"]],
        }
        timing = dict(parent, service=dict(parent["service"], observation=prior["fee"]))
        for calendar in parent["replay"]["calendars"]:
            stats["comparisons"] += 1
            bounds = {name: verify_optimum(layer[calendar][name], choices, calendar, prior["setting"], timing,
                                           depths, counts) for name, choices in policies.items()}
            base, attained = bounds["fixed"]
            original = baseline[calendar]["prefix"]
            assert base == Fraction(*original["lower"]) and attained == Fraction(*original["attained"])
            end_only = Fraction(*baseline[calendar]["terminal"]["attained"])
            for policy in ("reordered", "read_ahead"):
                low, upper = bounds[policy]
                assert low <= base and upper is not None and attained is not None and upper <= attained
                stats[f"{policy}_strict_win"] += upper < base
                stats[f"{policy}_attained_win"] += upper < attained
                if end_only < base and upper <= end_only:
                    stats[f"{policy}_recovers_terminal"] += 1
                    source = layer[calendar][policy]["source"]
                    for depth, bound in source.items():
                        stats[f"{policy}_recovered_source{depth}_supports_4"] += (
                            bound is not None and Fraction(*bound) >= 4
                        )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    directory = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    spec, _, parent, old = load_inputs(raw)
    numeric = json.loads((ROOT / parent["numerical_protocol"]).read_bytes())
    report = json.loads(gzip.decompress((directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(raw).hexdigest()
    counts = Counter()
    totals = {str(width): Counter() for width in parent["widths"]}
    pos = numeric["gemm_positions"]
    epsilon_unit = 1 << (302 + numeric["rms_epsilon_power"])
    scan_actions = set()
    for (_, n, group, _, _, captures, _), record, previous in zip(
        cohort_inputs(numeric), report["cohorts"], old["cohorts"], strict=True,
    ):
        assert group["keys"] == record["keys"] == previous["keys"]
        assert group["family"] == record["family"] == previous["family"]
        channels, outputs = n["channels_per_band"], n["active_outputs"]
        biases = [residual_inputs(x, outputs, pos, numeric["residual_multiplier"]) for x in captures]
        counts["cohorts"] += 1
        for bits, case, ref in zip(parent["widths"], record["cases"], previous["cases"], strict=True):
            assert bits == case["bits"] == ref["bits"]
            tiles = [residual_branch(linear(x, group["family"], channels, outputs, numeric["range_lanes"], pos, bits), b)
                     for x, b in zip(captures, biases, strict=True)]
            expected = admissions(tiles, epsilon_unit, parent["tolerance_denominator"], ref, counts)
            assert expected == case["menus"]
            scan_actions.update(map(tuple, expected["scans"]))
            stats = verify_menus(case, ref, old["hardware"], report["hardware"], parent,
                                 spec["backing_source_frames"], counts)
            totals[str(bits)].update(stats)
    assert len(scan_actions) == report["counts"]["new_scan_actions"]
    check_hardware(spec, parent, old, report["hardware"], sorted(scan_actions), counts)
    assert counts["checked_timing_graphs"] == report["counts"]["scan_timing_graphs"]
    audit = dict(counts=counts, totals=totals)
    (directory / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps(audit, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
