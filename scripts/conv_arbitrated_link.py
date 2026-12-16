"""Replay paired convolutions with explicit LHS and FP32 link reservations."""

import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from conv_result_release_granularity import space_at
from conv_supported_release_service import ROOT, loaded, plan_for, plane_order, reconstruct


PROTOCOL = ROOT / "data/conv-arbitrated-link-20261216/protocol.json"
MODES = ("direct", "external", "local")
PATTERNS = (("direct",) * 4, ("external",) * 4, ("local",) * 4,
            ("direct", "external") * 2, ("direct", "local") * 2)


@dataclass(frozen=True)
class State:
    bank: int = 0
    prepared: int = 0
    converter: int = -1
    commits: tuple = ()
    lhs: int = 0
    lhs_uses: tuple = ()
    matrix: int = 0
    raw: int = 0
    pending: tuple = ()
    egress: int = 0
    vector: int = 0
    sink: int = 0
    inputs: tuple = ()
    allocations: tuple = ()


def send(ready, tokens, direction, calendar, width):
    slot = (ready + width - 1) // width
    if calendar == "separate":
        return (slot + tokens) * width
    while tokens:
        tokens -= calendar[slot % len(calendar)] == direction
        slot += 1
    return slot * width


def credit(previous, slots):
    return previous[-slots] if len(previous) >= slots else 0


def retire_local(ready, frees, clock, calendar, token):
    active = Counter(frees)
    spatial = []
    for when in ready:
        active[when, 512] -= 1
        clock = send(max(clock, when), 2, "R", calendar, token)
        spatial.append(clock)
        active[clock, 512] += 1
    assert all(value >= 0 for value in active.values())
    return tuple(spatial), tuple(sorted(active.elements()))


def advance(state, plan, mode, setting, protocol):
    _, durations, jobs, targets, planes = plan
    calendar, token, capacity, rate = setting
    latency, interval, cast_slots, issue_time, prepare, inverse_time = rate
    inputs = protocol["raw_slots"]
    bank = max(state.bank, credit(state.inputs, inputs)) + 32
    prepared, ready = state.prepared, bank
    wino = mode != "direct"
    if wino:
        ready = prepared = max(bank, prepared) + prepare
    cast, commits = state.converter, list(state.commits)
    lhs, lhs_uses = state.lhs, list(state.lhs_uses)
    matrix, raw, egress, vector, sink = state.matrix, state.raw, state.egress, state.vector, state.sink
    allocations, pending = list(state.allocations), list(state.pending)
    outputs, plane_arrivals = [], [0] * 16
    issue_ready = max(ready, space_at(allocations, capacity, 10240 if wino else 512))
    for cut, count in enumerate(durations):
        if not wino and cut - 1 in targets:
            issue_ready = max(issue_ready, space_at(allocations, capacity, 512))
        for _ in range(jobs.count(cut)):
            cast = max(ready, cast + interval if cast >= 0 else 0, credit(commits, cast_slots))
            commits.append(max(matrix, cast + latency, commits[-1] if commits else 0))
        for i in range(count):
            lhs = send(max(lhs, issue_ready, credit(lhs_uses, protocol["lhs_slots"]), commits[-1] if commits else 0),
                       1, "F", calendar, token)
            retires = cut in targets and i == count - 1
            ready_return = credit(pending, protocol["pending_slots"]) if retires else 0
            start = max(matrix, lhs, ready_return)
            lhs_uses.append(start)
            matrix = start + issue_time
        if cut not in targets:
            continue
        if mode == "local":
            raw = max(raw, matrix) + protocol["local_plane_ticks"]
            pending.append(raw)
            plane_arrivals[planes[cut]] = raw
        else:
            egress = send(max(egress, matrix), 2, "R", calendar, token)
            pending.append(egress)
            if wino:
                plane_arrivals[planes[cut]] = egress
            else:
                vector = max(vector, egress) + 2
                outputs.append(vector)
                allocations.append((vector, 512))
    if wino:
        origin = min(vector, *plane_arrivals)
        ready_out, releases = reconstruct(tuple(time - origin for time in plane_arrivals), vector - origin,
                                          inverse_time // 24, "stream_precise")
        outputs = tuple(time + origin for time in ready_out)
        vector = outputs[-1]
        frees = tuple((time + origin, size) for time, size in releases)
        if mode == "local":
            outputs, frees = retire_local(outputs, frees, egress, calendar, token)
            egress = outputs[-1]
        allocations = sorted([*allocations, *frees])
    sink = outputs[-1]
    next_state = State(bank, prepared, cast, tuple(commits[-cast_slots:]), lhs,
                       tuple(lhs_uses[-protocol["lhs_slots"]:]), matrix, raw, tuple(pending[-protocol["pending_slots"]:]),
                       egress, vector, sink, (*state.inputs, matrix)[-inputs:],
                       tuple(event for event in allocations if event[0] > bank))
    return next_state, outputs


def normalize(state, settings):
    calendar, token, _, rate = settings
    origin = state.bank

    def relative(stamp):
        return max(0, stamp - origin)

    phase = origin % (token * (len(calendar) if calendar != "separate" else 1))
    last_cast = relative(state.converter + rate[1]) if state.converter >= 0 else 0
    clocks = tuple(map(relative, (state.prepared, state.lhs, state.matrix, state.raw, state.egress,
                                 state.vector, state.sink)))
    credits = tuple(tuple(map(relative, times)) for times in (state.commits, state.lhs_uses, state.pending, state.inputs))
    live = tuple((time - origin, size) for time, size in state.allocations)
    return phase, last_cast, clocks, credits, live


def work_bound(plans, modes, setting, protocol):
    calendar, token, _, rate = setting
    issues = sum(sum(plan[1]) for plan in plans)
    outgoing = sum(16 if mode == "external" else 4 for mode in modes)
    matrices = issues * rate[3]
    if calendar == "separate":
        feed, retires = issues * token, 2 * outgoing * token
    else:
        feed = Fraction(issues * token * len(calendar), calendar.count("F"))
        retires = Fraction(2 * outgoing * token * len(calendar), calendar.count("R"))
    local = sum(mode == "local" for mode in modes) * 16 * protocol["local_plane_ticks"]
    inverse = sum(mode != "direct" for mode in modes) * rate[-1] + len(modes) * 8
    bounds = {"lhs": feed, "egress": retires, "matrix": matrices, "local_plane": local,
              "vector": inverse, "bank": 32 * len(modes),
              "transform": sum(mode != "direct" for mode in modes) * rate[-2]}
    value = Fraction(max(bounds.values()))
    return [value.numerator, value.denominator], [key for key, demand in bounds.items() if demand == value]


def repeated(plans, pattern, settings, protocol):
    state, seen = State(), {}
    bound, limiting = work_bound(plans, pattern, settings, protocol)
    first = []
    for period in range(1, protocol["max_periods"] + 1):
        for plan, mode in zip(plans, pattern, strict=True):
            state, outputs = advance(state, plan, mode, settings, protocol)
            if period == 1:
                first.append(outputs)
        key = normalize(state, settings)
        if key in seen:
            earlier, bank, last = seen[key]
            assert state.bank - bank == state.sink - last
            drift = Fraction(state.bank - bank, period - earlier)
            assert drift >= Fraction(*bound)
            return {"drift": [drift.numerator, drift.denominator], "repeat": [earlier, period],
                    "first": first, "floor": bound, "floor_resources": limiting}
        seen[key] = period, state.bank, state.sink
    raise AssertionError("Periodic link state did not repeat")


def cases(protocol):
    parent = json.loads((ROOT / protocol["supported_protocol"]).read_bytes())
    groups, raw_rates = loaded(parent)
    for group in groups:
        assert len(group) == 4
        for calendar, token, capacity, raw in product(protocol["calendars"], protocol["token_ticks"],
                                                       protocol["result_bytes"], raw_rates):
            scale = parent["time_scale"]
            rate = tuple(value if i == 2 else scale * value for i, value in enumerate(raw))
            yield group, (calendar, token, capacity, rate)


def snapshots(raw):
    protocol = json.loads(raw)
    totals, results = Counter(), []
    for group, setting in cases(protocol):
        ordered = plane_order("site_first")
        menus = [{"direct": plan_for(row, "joint", ordered), "winograd": plan_for(row, "winograd", ordered)} for row in group]
        values = []
        for pattern in PATTERNS:
            plans = [row["direct" if mode == "direct" else "winograd"] for mode, row in zip(pattern, menus, strict=True)]
            values.append(repeated(plans, pattern, setting, protocol))
        calendar = setting[0]
        scores = [Fraction(*item["drift"]) for item in values]
        for i, name in enumerate(MODES[1:], start=1):
            outcome = name if scores[i] < scores[0] else "direct" if scores[i] > scores[0] else "tie"
            totals[f"{calendar}/{name}/{outcome}"] += 1
        totals[f"{calendar}/mixed_tops_pure"] += min(scores[3:]) < min(scores[:3])
        results.append({"key": [row["key"] for row in group], "family": group[0]["family"],
                        "setting": [*setting[:3], list(setting[3])], "paths": values})
    return {"protocol_sha256": sha256(raw).hexdigest(), "cases": results, "totals": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    data = snapshots(PROTOCOL.read_bytes())
    target.mkdir(parents=True, exist_ok=False)
    (target / "summary.json.gz").write_bytes(gzip.compress(json.dumps(data, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"cases": len(data["cases"]), "totals": data["totals"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
