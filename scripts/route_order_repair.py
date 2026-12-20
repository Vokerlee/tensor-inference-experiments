"""Reschedule only ports involved in a changed tensor-ready contract."""

import argparse
from collections import Counter, defaultdict
from graphlib import TopologicalSorter
from itertools import combinations
import json
from pathlib import Path
from time import process_time_ns

from check_transfer_insertion_windows import RecordSchedules, build_graph
from residual_k_service_calendar import Calendar
from route_order_transfer import (
    ARCHIVE, CAPACITY, COHORT, COPY_STAGE, FRONTIER, PAIRS, PARENT, RATES, RESULT_CAPACITY, SDXL_LAYOUTS,
    ChainedProjection, QKVTrace, Shape, cycle_summary, make_fit, map_tasks, phased_tail, port_order,
    realize_fit, recipe_rows, sana_endpoints, shortcut_model, starters, ROUTES,
)


ROOT = Path(__file__).resolve().parents[1] / "reports/statistics"
REFERENCE = ROOT / "2026-12-20-route-order-transfer"
SANA_DEADLINE = dict(first=650_000, raw=1_507_535)


class Transcript(RecordSchedules, Calendar):
    pass


def scores(finish, endpoints, suffix):
    return {key: max(finish[n] for n in nodes) + (suffix if key == "final" else 0)
            for key, nodes in endpoints.items()}


def objective(result, deadlines):
    late = [max(0, result[name] - deadline) for name, deadline in deadlines.items()]
    return max(late, default=0), sum(late), result["final"]


def critical_ports(tasks, graph, lanes, endpoints):
    pending = list(endpoints)
    found = set(pending)
    end, parents = graph["end"], graph["parents"]
    edges = defaultdict(set)
    for port, order in lanes.items():
        for left, right in zip(order, order[1:]):
            edges[left, right].add(port)
    ports = set()
    while pending:
        node = pending.pop()
        start = end[node] - tasks[node][1]
        for parent in parents[node]:
            if end[parent] != start:
                continue
            if parent not in tasks[node][3]:
                ports.update(edges[parent, node])
            if parent not in found:
                found.add(parent)
                pending.append(parent)
    return ports


def audit_original(calendar, starts, ends):
    work = Counter()
    for i, (resource, ticks, _, _) in enumerate(calendar.tasks):
        for port in {resource, *calendar.exclusive_accesses.get(i, ())}:
            work[port] += ticks
    calendar.audit(starts, ends, work)


def schedule_repair(calendar, graph, lanes, released):
    """Issue only within the modified graph and retain all hardware locks."""
    order = list(TopologicalSorter(dict(enumerate(graph["parents"]))).static_order())
    inverse = {old: new for new, old in enumerate(order)}
    dispatcher = Transcript(calendar.rates["dma"], calendar.rates["result"], calendar.rates["matrix"])
    dispatcher.rates = calendar.rates.copy()
    for local, original in enumerate(order):
        port, ticks, kind, _ = calendar.tasks[original]
        dispatcher.tasks.append((port, ticks, kind, sorted(inverse[p] for p in graph["parents"][original])))
        if original in calendar.exclusive_accesses:
            dispatcher.exclusive_accesses[local] = calendar.exclusive_accesses[original]

    dispatcher.simulate("critical")
    s, f = dispatcher.traces["critical"]
    starts = [s[inverse[i]] for i in range(len(order))]
    ends = [f[inverse[i]] for i in range(len(order))]
    audit_original(calendar, starts, ends)
    assert all(ends[a] <= starts[b] for p, lane in lanes.items() if p not in released
               for a, b in zip(lane, lane[1:]))
    return ends


def repair(old, new, endpoints, suffix, deadlines):
    began = process_time_ns()
    mapping, cause = map_tasks(old, new)
    if cause:
        return dict(status=cause, planner_ns=process_time_ns() - began)
    assert all({mapping[i] for i in before} == set(after) for before, after in endpoints.values())
    original_ep = {k: v[0] for k, v in endpoints.items()}
    target_ep = {k: v[1] for k, v in endpoints.items()}
    p, times = min(old.traces.items(),
                   key=lambda row: objective(scores(row[1][1], original_ep, suffix), deadlines))
    old_score = scores(times[1], original_ep, suffix)
    lane = port_order(old, times[0], mapping)
    inherited = build_graph(new.tasks, lane)
    tested = 1
    base = None
    just_in_time = None
    options = []
    if inherited is None:
        cycle = cycle_summary(new.tasks, lane, set())
        implicated = cycle["ports"]
        candidates = [*(tuple([port]) for port in implicated),
                      *(pair for pair in combinations(sorted(lane), 2) if set(implicated).intersection(pair))]
    else:
        new_end = inherited["end"]
        starts = [e - task[1] for e, task in zip(new_end, new.tasks, strict=True)]
        audit_original(new, starts, new_end)
        base = scores(new_end, target_ep, suffix)
        just_in_time = [k for k in deadlines if base[k] > deadlines[k]] or ["final"]
        critical = [i for k in just_in_time for i in target_ep[k] if new_end[i] == base[k] - (suffix if k == "final" else 0)]
        candidates = [(port,) for port in sorted(critical_ports(new.tasks, inherited, lane, critical))]
    for released in candidates:
        if options and len(released) > len(options[0][1]):
            break
        candidate = build_graph(new.tasks, {key: value for key, value in lane.items() if key not in released})
        tested += 1
        if candidate is None:
            continue
        low = scores(candidate["end"], target_ep, suffix)
        if base is None or objective(low, deadlines) < objective(base, deadlines):
            options.append((objective(low, deadlines), released, candidate, low))
    if not options:
        return dict(status="inherited" if base is not None else "unresolved", original=old_score,
                    policy=p, inherited=base, chosen=base, probes=tested, planner_ns=process_time_ns()-began)
    _, released, candidate, floor = min(options, key=lambda x: (x[0], x[1]))
    realized = scores(schedule_repair(new, candidate, lane, released), target_ep, suffix)
    chosen = min([base, realized] if base is not None else [realized], key=lambda row: objective(row, deadlines))
    return dict(status="repaired", original=old_score, policy=p, inherited=base, candidate=realized,
                chosen=chosen, released=list(released), relaxed=floor, probes=tested,
                reschedules=1, planner_ns=process_time_ns()-began)


def sana():
    parent, geometry, receiver = [json.loads(p.read_bytes()) for p in (COHORT, ARCHIVE, PARENT)]
    shape = Shape(**geometry["shape"])
    narrow = next(r for r in geometry["results"] if r["profile"] == "narrow")
    capacity = next(r for r in narrow["capacities"] if r["capacity"] == CAPACITY)
    recipes = {name: plan for name, plan, approximated in starters(shape, capacity) if not approximated}
    tail = phased_tail(shape, receiver["geometry"], dict(zip(
        ("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick"), RATES, strict=True)))
    suffix = tail["phases"]["qk_dma"] + tail["phases"]["qk_vector"]
    cases = []
    for case, original in recipe_rows(parent).items():
        label, retain, recycle = case
        models = {}
        for route in sorted({name for pair in PAIRS for name in pair}):
            cal = QKVTrace(original["quota"], ROUTES[route])
            add = {} if any(route == source for source, _ in PAIRS) else {"policies": ()}
            options = realize_fit(shape, make_fit(shape, recipes[label], original["quota"], False),
                                  label, False, original["quota"], retain, True, tail, cal,
                                  ChainedProjection, recycle=recycle, **add)
            assert options["traffic"] == original["traffic"] and options["result_bytes"] == original["result_bytes"]
            models[route] = cal
        for source, target in PAIRS:
            old, new = models[source], models[target]
            metrics = {k: (v, sana_endpoints(new)[k]) for k, v in sana_endpoints(old).items()}
            cases.append(dict(case=list(case), source=source, target=target,
                              **repair(old, new, metrics, suffix, SANA_DEADLINE)))
        print(label, retain, recycle, flush=True)
    reference = json.loads((REFERENCE / "sana.json").read_bytes())
    assert reference["deadline"] == SANA_DEADLINE
    record = {(tuple(row["case"]), row["source"], row["target"]): row for row in reference["cases"]}
    for row in cases:
        previous = record[tuple(row["case"]), row["source"], row["target"]]
        row["explicit_target"] = previous["explicit_target"]
    return dict(deadline=SANA_DEADLINE, oracle=reference["oracle"], cases=cases)


def sdxl():
    configs = {row["name"]: row for row in json.loads(FRONTIER.read_bytes())["cuts"]}
    source = json.loads(SDXL_LAYOUTS.read_bytes())
    rows = []
    for archive in source["results"]:
        if archive["reader"] != 0:
            continue
        cut = configs[archive["cut"]]
        for index, layout in enumerate(archive["candidates"]):
            extra = COPY_STAGE + layout["static_counts"][2] * cut["k"] * 2
            if not layout["static_counts"][1] or layout["result_peak"] + extra > RESULT_CAPACITY:
                continue
            for sliced in (False, True):
                calendars, outcomes = zip(*(shortcut_model(cut, layout, sliced, deferred) for deferred in (False, True)))
                assert outcomes[0]["bytes"] == outcomes[1]["bytes"]
                for source_mode in (0, 1):
                    old = calendars[source_mode]
                    new = calendars[1 - source_mode]
                    ends = dict(final=(list(range(len(old.tasks))), list(range(len(new.tasks)))))
                    rows.append(dict(cut=cut["name"], layout=index, fragments=sliced, source_deferred=bool(source_mode),
                                     **repair(old, new, ends, 0, {})))
        print(cut["name"], len(rows), flush=True)
    source = json.loads((REFERENCE / "sdxl.json").read_bytes())
    indexed = {(r["cut"], r["layout"], r["fragments"], r["source_deferred"]): r for r in source["cases"]}
    for row in rows:
        prior = indexed[row["cut"], row["layout"], row["fragments"], row["source_deferred"]]
        assert row["original"]["final"] == prior["explicit_source"]
        row["explicit_target"] = prior["explicit_target"]
    return dict(cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("sana", "sdxl"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = sana() if args.cohort == "sana" else sdxl()
    args.output.write_text(json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
