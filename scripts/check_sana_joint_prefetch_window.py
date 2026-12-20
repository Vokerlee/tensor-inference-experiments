"""Compare fixed starts, retimed port orders, and unrestricted SANA deadlines."""

import argparse
from collections import Counter
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from check_sana_cross_q_prefetch import (
    ARG_START, PARENT, PREFETCH_BYTES, QUOTA, REPORTS, free_windows, run,
)
from check_transfer_insertion_windows import build_graph, service_order
from deadline_service_screen import screen
from joint_port_gap import joint_window
from residual_k_service_calendar import PRIORITIES, Calendar
from residual_layer_placement import ceil_div


PORTS = ("dma", "argument")
PREFETCH = REPORTS / "2026-12-20-sana-cross-q-prefetch/result.json"


def constraints(cal, attention, output, targets):
    named = dict(raw=cal.raw_exports, first_qkv=attention["first_qkv"],
                 first_attention=attention["first"], first=output["first"], full=output["full"])
    stops = {}
    for key, nodes in named.items():
        for node in nodes:
            stops[node] = min(stops.get(node, targets[key]), targets[key])
    return named, stops


def checked_insertion(cal, orders, named, stops, times, ticks, ready, deadline, horizon):
    insert, a, b = times
    augmented = deepcopy(cal)
    node = add_prefetch(augmented, ready, ticks)
    trial_lanes = {k: list(v) for k, v in orders.items()}
    for lane, gap in zip(PORTS, (a, b), strict=True):
        trial_lanes[lane].insert(gap, node)
    graph = build_graph(augmented.tasks, trial_lanes, not_before={node: insert})
    assert graph is not None
    end = graph["end"]
    start = [when - task[1] for when, task in zip(end, augmented.tasks, strict=True)]
    assert start[node] == insert and end[node] <= deadline
    assert all(end[i] <= d for i, d in stops.items()) and max(end) <= horizon
    work = {port: sum(augmented.tasks[i][1] for i in jobs) for port, jobs in trial_lanes.items()}
    augmented.audit(start, end, work)
    return dict(window=[start[node], end[node]],
                endpoints={k: max(end[i] for i in ids) for k, ids in named.items()},
                digest=sha256(json.dumps(end, separators=(",", ":")).encode()).hexdigest())


def add_prefetch(cal, ready, ticks):
    node = cal.add("dma", PREFETCH_BYTES, "cross_q_rhs_prefetch", ready, ticks=ticks)
    cal.exclusive_accesses[node] = ("argument",)
    cal.consumer_reservations.append((node, ready, "argument", ARG_START, ARG_START + PREFETCH_BYTES))
    return node


def unrestricted(cal, ready, named, stops, deadline, horizon, ticks):
    test = deepcopy(cal)
    insert = add_prefetch(test, ready, ticks)
    reasons = screen(test.tasks, test.exclusive_accesses, stops | {insert: deadline}, horizon,
                     complete_contained=True)
    results = {}
    for policy in PRIORITIES:
        row = test.simulate(policy)
        start, end = test.trace
        metrics = {k: max(end[i] for i in nodes) for k, nodes in named.items()}
        ok = end[insert] <= deadline and row["finish"] <= horizon and all(end[i] <= d for i, d in stops.items())
        assert not (ok and reasons)
        results[policy] = dict(start=start[insert], finish=end[insert], endpoints=metrics, legal=ok)
    return dict(exclusion=reasons, policies=results)


def probe(cal, attention, output, row, reference):
    limits = reference["metrics"]
    if (row["placement"] != "backed" or row["format"] not in {"port_codec", "back_alternate"}
            or row["split_lease"] > QUOTA or any(row["metrics"][key] > limit for key, limit in limits.items())):
        return None
    assert max(attention["argument_peak"], output["peak_argument"]) <= ARG_START
    start, end = cal.trace
    orders = service_order(cal.tasks, start, cal.exclusive_accesses)
    assert end == build_graph(cal.tasks, orders)["end"]
    ticks = ceil_div(PREFETCH_BYTES, min(cal.rates[lane] for lane in PORTS))
    assert ticks == 640
    ready = attention["qkv_end"]
    deadline, horizon = limits["first"], limits["full"]
    named, stops = constraints(cal, attention, output, limits)
    windows = free_windows(orders, start, end, end[ready], deadline)
    fixed = max(hi - lo for lo, hi in windows)
    window = joint_window(cal.tasks, orders, PORTS, ready, deadline, stops, horizon, ticks)
    witnesses = {key: checked_insertion(cal, orders, named, stops, window[key], ticks, ready, deadline, horizon)
                 for key in ("earliest", "latest") if window[key] is not None}
    return dict(format=row["format"], policy=row["policy"], previous_digest=row["digest"],
                fixed_longest=fixed, retimed=window, witnesses=witnesses,
                unrestricted=unrestricted(cal, ready, named, stops, deadline, horizon, ticks))


def brute(tasks, lanes, ready, deadline, targets, horizon, ticks):
    best = None
    last = None
    count = 0
    request = len(tasks)
    augmented = [*tasks, ("dma", ticks, "request", [ready])]
    for a in range(len(lanes["dma"]) + 1):
        for b in range(len(lanes["argument"]) + 1):
            order = {k: v.copy() for k, v in lanes.items()}
            order["dma"].insert(a, request)
            order["argument"].insert(b, request)
            first = None
            late = None
            for tick in range(deadline - ticks + 1):
                graph = build_graph(augmented, order, not_before={request: tick})
                if graph is None:
                    break
                starts = graph["end"][request] - ticks
                if (graph["end"][request] > deadline or graph["finish"] > horizon or
                        any(graph["end"][i] > d for i, d in targets.items())):
                    continue
                point = starts, a, b
                first = min(point, first) if first is not None else point
                late = max(point, late) if late is not None else point
            if first is not None:
                count += 1
                best = min(first, best) if best is not None else first
                last = max(late, last) if last is not None else late
    return best, last, count


class SmallCalendar(Calendar):
    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        self.starts = started


def calibrate():
    rng = Random(414)
    counts = Counter()
    for _ in range(140):
        cal = SmallCalendar(1, 1, 1)
        cal.rates["argument"] = 1
        ready = cal.add("argument", 0, "qkv_end", ticks=rng.randint(0, 3))
        for i in range(1, rng.randint(4, 9)):
            resource = PORTS[i % 2]
            op = cal.add(resource, 0, "row_ready",
                         *(j for j in range(i) if rng.random() < 0.25), ticks=rng.randint(1, 3))
            if rng.random() < 0.2:
                cal.exclusive_accesses[op] = tuple(p for p in PORTS if p != resource)
        cal.simulate("critical")
        lanes = service_order(cal.tasks, cal.starts, cal.exclusive_accesses)
        original = build_graph(cal.tasks, lanes)
        horizon = original["finish"] + rng.randint(0, 4)
        targets = {i: min(horizon, t + rng.randint(0, 4)) for i, t in enumerate(original["end"])}
        deadline = rng.randint(original["end"][ready], horizon)
        ticks = rng.randint(1, 4)
        found = joint_window(cal.tasks, lanes, PORTS, ready, deadline, targets, horizon, ticks)
        expected = brute(cal.tasks, lanes, ready, deadline, targets, horizon, ticks)
        assert (found["earliest"], found["latest"], found["pairs"]) == expected, (found, expected)
        counts["feasible" if found["pairs"] else "blocked"] += 1
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    controls = calibrate()
    prior = json.loads(gzip.decompress(PARENT.read_bytes()))
    reference = prior["results"]["published"]["reference"]
    parent_probe = json.loads(PREFETCH.read_bytes())
    results = []

    def observe(cal, attention, output, row):
        result = probe(cal, attention, output, row, reference)
        if result is None:
            return
        old = next(r for r in parent_probe["candidates"] if (r["format"], r["policy"]) == (row["format"], row["policy"]))
        assert old["largest_idle"] == result["fixed_longest"]
        evidence = next(r for r in prior["candidates"] if all(row[k] == r[k] for k in
                        ("format", "placement", "policy", "variant", "early_panels")))
        assert row["digest"] == evidence["digest"]
        results.append(result)

    workflow = run("wide", port_side=True, observe_candidate=observe)
    assert workflow["results"]["published"]["reference"] == reference
    assert len(results) == 4
    args.output.write_text(json.dumps(dict(predecessor_sha256=sha256(PREFETCH.read_bytes()).hexdigest(),
                                           controls=controls, results=results, limits=reference["metrics"]),
                                      sort_keys=True, separators=(",", ":")) + chr(10), encoding="utf-8")


if __name__ == "__main__":
    main()
