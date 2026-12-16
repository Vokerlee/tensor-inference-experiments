"""Replay convolution release lifetimes with the actual separable inverse graph."""

import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from conv_cohort_service import EMPTY, cohorts, prepared_plan
from conv_format_lifetimes import frozen, records
from conv_periodic_cohort_service import signature
from conv_result_release_granularity import space_at


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-supported-release-service-20261216/protocol.json"
MASK = ((0, 1, 2), (1, 2, 3))
VEC_BYTES = 512


def plane_order(name):
    if name == "raster":
        return tuple(range(16))
    visited = {}
    for y, x in product(range(2), repeat=2):
        for i, j in product(MASK[y], MASK[x]):
            visited[i * 4 + j] = None
    return tuple(visited)


def inverse_graph():
    tasks, vertical, spatial = {}, {}, []

    def operation(*dependencies):
        name = 16 + len(tasks)
        tasks[name] = dependencies
        return name

    for col in range(4):
        first = operation(col, 4 + col)
        top = operation(first, 8 + col)
        lower = operation(4 + col, 8 + col, first)
        bottom = operation(lower, 12 + col)
        vertical[0, col], vertical[1, col] = top, bottom
    for y, x in product(range(2), repeat=2):
        a, b, c = (vertical[y, column] for column in MASK[x])
        spatial.append(operation(operation(a, b), c))
    assert len(tasks) == 24
    receiver = []
    for output in spatial:
        receiver.append(operation(output, *receiver[-1:]))
    return tasks, vertical, spatial, receiver


INVERSE, VERTICAL, SPATIAL, RECEIVER = inverse_graph()


@lru_cache(maxsize=16384)
def reconstruct(plane_ready, prior, add, mode):
    if mode == "barrier":
        all_done = max(prior, max(plane_ready)) + 24 * add
        endpoints = tuple(all_done + 2 * (i + 1) for i in range(4))
        return endpoints, ((all_done, 16 * VEC_BYTES), *((t, VEC_BYTES) for t in endpoints))
    timestamps = dict(enumerate(plane_ready))
    available = dict(INVERSE)
    time = prior
    while available:
        start, _, task = min((max(time, *(timestamps[read] for read in deps)), candidate not in RECEIVER, candidate)
                             for candidate, deps in available.items() if all(read in timestamps for read in deps))
        time = timestamps[task] = start + (2 if task in RECEIVER else add)
        del available[task]
    endpoints = tuple(timestamps[name] for name in RECEIVER)
    if mode == "stream_hold":
        inverse_done = max(timestamps[name] for name in SPATIAL)
        frees = [(inverse_done, 16 * VEC_BYTES)]
    else:
        frees = []
        for col in range(4):
            for output_row in range(2):
                vertical = VERTICAL[output_row, col]
                frees.append((max(timestamps[node] for node, deps in INVERSE.items() if vertical in deps), VEC_BYTES))
            bottom = VERTICAL[1, col]
            frees.extend(((max(timestamps[VERTICAL[0, col]], timestamps[bottom - 1]), VEC_BYTES),
                          (timestamps[bottom], VEC_BYTES)))
    frees.extend((when, VEC_BYTES) for when in endpoints)
    return endpoints, tuple(sorted(frees))


def plan_for(item, mode, ps):
    _, durations, jobs, targets = prepared_plan(item, mode)
    if mode != "winograd":
        return (mode, durations, jobs, targets, ())
    assert targets == tuple(range(16)) and len(jobs) == len(set(jobs))
    return mode, tuple(durations[plane] for plane in ps), tuple(i for i, plane in enumerate(ps) if plane in jobs), targets, ps


def step(state, plan, limits, rate, release):
    inputs, cap = limits
    latency, interval, slots, issue, prepare, inverse = rate
    family, durations, jobs, targets, order = plan
    wino = family == "winograd"
    bank, transform, launch, commits, matrix, link, vector, queue, releases = state
    bank = max(bank, queue[-inputs] if len(queue) >= inputs else 0) + 32
    if wino:
        transform = max(transform, bank) + prepare
    ready = transform if wino else bank
    active = list(releases)
    need = 20 * VEC_BYTES if wino else VEC_BYTES
    matrix = max(ready, matrix, space_at(active, cap, need))
    history = list(commits)
    just_returned = []
    for index, count in enumerate(durations):
        if not wino and index and index - 1 in targets:
            matrix = max(matrix, space_at(active, cap, VEC_BYTES))
        for _ in range(jobs.count(index)):
            launch = max(ready, launch + interval if launch >= 0 else 0, history[-slots] if len(history) >= slots else 0)
            history.append(max(matrix, launch + latency, history[-1] if history else 0))
        matrix = max(matrix, history[-1] if history else 0) + count * issue
        if index in targets:
            link = max(link, matrix) + 4
            if wino:
                just_returned.append(link)
            else:
                vector = max(vector, link) + 2
                just_returned.append(vector)
                active.append((vector, VEC_BYTES))
    if wino:
        plane_ready = [0] * 16
        for plane, stamp in zip(order, just_returned, strict=True):
            plane_ready[plane] = stamp
        origin = min(vector, *plane_ready)
        relative, releases_at = reconstruct(tuple(time - origin for time in plane_ready), vector - origin,
                                            inverse // 24, release)
        outputs = tuple(time + origin for time in relative)
        freed = [(time + origin, size) for time, size in releases_at]
        vector = outputs[-1]
        active.extend(freed)
    else:
        outputs = tuple(just_returned)
    assert all(a[0] <= b[0] for a, b in zip(active, active[1:]))
    next_state = (bank, transform, launch, tuple(history[-slots:]), matrix, link, vector,
                  (*queue, matrix)[-inputs:], tuple(event for event in active if event[0] > bank))
    return next_state, outputs


def repeat(plans, limits, rate, release, cap):
    state, seen = EMPTY, {}
    first = None
    for period in range(1, cap + 1):
        returns = []
        for plan in plans:
            state, outputs = step(state, plan, limits, rate, release)
            returns.append(outputs)
        if first is None:
            first = returns
        stamp = state[0]
        key = signature(state, limits[0], rate[2], rate[1])
        if key in seen:
            previous, older, sink = seen[key]
            assert stamp - older == state[6] - sink
            delta = Fraction(stamp - older, period - previous)
            return {"drift": [delta.numerator, delta.denominator], "repeat": [previous, period], "first": first}
        seen[key] = period, stamp, state[6]
    raise AssertionError("Periodic state did not repeat within the declared limit")


def loaded(protocol):
    parent = json.loads((ROOT / protocol["cohort_protocol"]).read_bytes())
    source = records(frozen(parent, "tile_evidence"))
    assert source["protocol_sha256"] == parent["tile_protocol_sha256"]
    return cohorts(source["cases"], parent["cohort_size"]), parent["rates"]


def count_choices(settings):
    counts = Counter()
    for item in settings:
        cases = item["cases"]
        wide, wino = cases[0], cases[-1]
        ratio = (Fraction(*wide["drift"]), Fraction(*wino["drift"]))
        finish = (wide["first"][-1][-1], wino["first"][-1][-1])
        for label, (a, b) in (("period", ratio), ("drained", finish)):
            counts.setdefault(f'{item["rule"]}/{item["order"]}/{label}/tie', 0)
            winner = "im2col" if a < b else "winograd" if a > b else "tie"
            counts[f'{item["rule"]}/{item["order"]}/{label}/{winner}'] += 1
        best = min(Fraction(*case["drift"]) for case in cases)
        counts[f'{item["rule"]}/{item["order"]}/mixed_beats_pure'] += best < min(ratio)
        counts["evaluated_paths"] += len(cases)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    batches, rates = loaded(protocol)
    settings = []
    for group in batches:
        masks = list(product(protocol["choices"], repeat=len(group)))
        for order, rule, rate, memory in product(protocol["plane_orders"], protocol["release_models"],
                                                 rates, protocol["result_bytes"]):
            scale = protocol["time_scale"]
            times = tuple(value if i == 2 else value * scale for i, value in enumerate(rate))
            options = [{mode: plan_for(item, mode, plane_order(order)) for mode in protocol["choices"]} for item in group]
            limits = protocol["input_slots"], memory
            plans = [[option[mode] for mode, option in zip(mask, options, strict=True)] for mask in masks]
            choices = [repeat(plan, limits, times, rule, protocol["max_periods"]) for plan in plans]
            settings.append({"key": [item["key"] for item in group], "family": group[0]["family"], "rate": list(times),
                             "memory": memory, "order": order, "rule": rule, "cases": choices})
    target.mkdir(parents=True, exist_ok=False)
    report = {"protocol_sha256": sha256(raw).hexdigest(), "settings": settings, "totals": count_choices(settings)}
    (target / "summary.json.gz").write_bytes(gzip.compress(json.dumps(report, sort_keys=True).encode(), mtime=0))
    print(f"Computed {len(settings)} matched periodic layouts", flush=True)


if __name__ == "__main__":
    main()
