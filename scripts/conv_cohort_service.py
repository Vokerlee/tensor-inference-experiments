"""Exact fixed-order service and mode selection for short convolution cohorts."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from conv_format_lifetimes import frozen, records


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-cohort-service-20261216/protocol.json"


def cohorts(cases, size):
    groups = defaultdict(list)
    for row in cases:
        groups[row["key"][0], row["family"]].append(row)
    result = []
    for group in groups.values():
        for offset in range(0, len(group), size):
            result.append(group[offset:offset + size])
    return result


def reservations(mode, layout):
    return 10240 if layout == "fixed" or mode == "winograd" else 2048


def prepared_plan(item, mode):
    plan = item["plans"][mode]
    # All raw records are acquired before any conversion in a tile.
    return (mode, tuple(plan["duration"]), tuple(job[0] for job in plan["jobs"]),
            tuple(plan["targets"]))


def advance(state, plan, limits, rate):
    """Advance the five shared stages, carrying earlier release times."""
    inputs, result_cap, layout = limits
    latency, interval, slots, matrix, prepare, inverse = rate
    mode, durations, deadlines, targets = plan
    wino = mode == "winograd"
    bank_done, prep_free, q_start, commits, matrix_done, returned, receiver, matrices, results = state
    read_acquire = max(bank_done, matrices[-inputs] if len(matrices) >= inputs else 0)
    bank_done = read_acquire + 16
    if wino:
        prep_free = max(prep_free, bank_done) + prepare
        ready = prep_free
    else:
        ready = bank_done

    footprint = reservations(mode, layout)
    result_wait = 0
    used = footprint
    for done, amount in reversed(results):
        if used + amount > result_cap:
            result_wait = done
            break
        used += amount
    timestamp = max(ready, matrix_done, result_wait)
    q_history = list(commits)
    finishes = []
    job = 0
    for cut, count in enumerate(durations):
        while job < len(deadlines) and deadlines[job] == cut:
            next_start = ready if q_start < 0 else max(ready, q_start + interval)
            if len(q_history) >= slots:
                next_start = max(next_start, q_history[-slots])
            q_start = next_start
            publish = max(timestamp, q_start + latency, q_history[-1] if q_history else 0)
            q_history.append(publish)
            job += 1
        if q_history:
            timestamp = max(timestamp, q_history[-1])
        timestamp += count * matrix
        finishes.append(timestamp)
    assert job == len(deadlines)
    first, vector_done = None, receiver
    for index in targets:
        returned = max(returned, finishes[index]) + 2
        if not wino:
            vector_done = max(returned, vector_done) + 1
            if first is None:
                first = vector_done
    if wino:
        vector_start = max(returned, vector_done) + inverse
        first, vector_done = vector_start + 1, vector_start + 4
    next_state = (bank_done, prep_free, q_start, tuple(q_history[-slots:]), timestamp, returned,
                  vector_done, (*matrices, timestamp), (*results, (vector_done, footprint)))
    return next_state, (first, vector_done)


EMPTY = (0, 0, -1, (), 0, 0, 0, (), ())


def solve(plans, limits, rate, choices):
    # Results are released in tile order. Indexed input/result reuse
    # supplies backpressure without a global scheduler.
    single = [min(choices, key=lambda mode: (advance(EMPTY, tile[mode], limits, rate)[1][1], mode))
              for tile in plans]

    def sequence(queue):
        state = EMPTY
        timeline = []
        for tile, mode in zip(plans, queue, strict=True):
            state, endpoints = advance(state, tile[mode], limits, rate)
            timeline.append(endpoints)
        return dict(modes=list(queue), times=timeline, last=timeline[-1][1])

    greedy = sequence(single)
    pure = {mode: sequence([mode] * len(plans))["last"] for mode in choices}
    best = greedy
    examined = 0

    def visit(depth, state, modes, timeline):
        nonlocal best, examined
        if depth == len(plans):
            examined += 1
            score = timeline[-1][1]
            if score < best["last"]:
                best = dict(modes=list(modes), times=list(timeline), last=score)
            return
        seen = set()
        for mode in choices:
            item = plans[depth][mode]
            signature = (item[0] == "winograd", *item[1:])
            if signature in seen:
                continue
            seen.add(signature)
            next_state, endpoints = advance(state, item, limits, rate)
            visit(depth + 1, next_state, modes + (mode,), timeline + (endpoints,))

    visit(0, EMPTY, (), ())
    return dict(greedy=greedy, pure=pure, exact=best, distinct_leaves=examined)


def evaluate(group, protocol):
    tested = []
    modes = protocol["choices"]
    plans = [{mode: prepared_plan(item, mode) for mode in modes} for item in group]
    for inputs, cap, layout, rate in product(protocol["input_slots"], protocol["result_budget_bytes"],
                                             protocol["result_layouts"], protocol["rates"]):
        limits = inputs, cap, layout
        choices = solve(plans, limits, rate, modes)
        tested.append(dict(limits=limits, rate=rate, result=choices))
    return dict(keys=[item["key"] for item in group], family=group[0]["family"], tested=tested)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    frozen(spec, "tile_protocol")
    grid = records(frozen(spec, "tile_evidence"))
    assert grid["protocol_sha256"] == spec["tile_protocol_sha256"]
    result = [evaluate(group, spec) for group in cohorts(grid["cases"], spec["cohort_size"])]
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cohorts=result)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print("Optimized tile choices in", len(result), "cohorts", flush=True)


if __name__ == "__main__":
    main()
