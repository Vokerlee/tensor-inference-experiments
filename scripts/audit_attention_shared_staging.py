"""Check shared-link schedules through independent precedence graphs."""

import argparse
from collections import Counter, defaultdict, deque
import gzip
from itertools import combinations, product
import json
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/attention-shared-staging-20261216/protocol.json"
ARCHIVE = ROOT / "reports/statistics/2026-12-16-operand-retention-contract/evidence.zip"


def prepare_graph(trace, capacity, ticks, rules):
    count = len(trace)
    demands = defaultdict(list)
    for issue, (row, _) in enumerate(trace):
        demands[row].append(issue)
    heads = sorted(uses[0] for uses in demands.values())
    tails = sorted(uses[-1] for uses in demands.values())
    links = []
    cost = {}
    for i, (_, miss) in enumerate(trace):
        p, m = ("P", i), ("M", i)
        cost[p] = rules["lhs_ticks"] + miss * rules["panel_ticks"]
        links.append((p, m, cost[p]))
        if i:
            links.append((("M", i - 1), p, 0))
            links.append((("M", i - 1), m, ticks))
    for j, tail in enumerate(tails):
        r = ("R", j)
        cost[r] = rules["return_ticks"]
        links.append((("M", tail), r, ticks))
    for j, head in enumerate(heads[capacity:]):
        links.append((("R", j), ("M", head), rules["return_ticks"]))
    return links, cost, count, len(tails)


def completion(graph, order):
    arcs, cost, n, rows = graph
    assert (order.count("P"), order.count("R")) == (n, rows)
    indegree, children, starts = Counter(), defaultdict(list), {}
    p = r = 0
    prev = None
    links = []
    for mode in order:
        if mode == "P":
            node = mode, p
            p += 1
        else:
            assert mode == "R"
            node = mode, r
            r += 1
        if prev is not None:
            links.append((prev, node, cost[prev]))
        prev = node
    for a, b, delay in (*arcs, *links):
        indegree[b] += 1
        children[a].append((b, delay))
        starts[a] = starts[b] = 0
    ready = deque(node for node in starts if indegree[node] == 0)
    visited = 0
    while ready:
        a = ready.popleft()
        visited += 1
        for b, delay in children[a]:
            starts[b] = max(starts[b], starts[a] + delay)
            indegree[b] -= 1
            if indegree[b] == 0:
                ready.append(b)
    if visited != len(starts):
        return None, visited
    return starts[prev] + cost[prev], visited


def exhaustive(graph):
    _, _, n, rows = graph
    size = n + rows
    best, checked = None, 0
    for drain_slots in combinations(range(size), rows):
        actions = ["P"] * size
        for index in drain_slots:
            actions[index] = "R"
        result, _ = completion(graph, actions)
        if result is not None and (best is None or result < best):
            best = result
        checked += 1
    return best, checked


def release_tail_bound(graph, ticks, rules):
    base, cost, n, rows = graph
    sink = ("Z", 0)
    outgoing, incoming = defaultdict(list), defaultdict(list)
    extra = [(("R", j), ("R", j + 1), rules["return_ticks"]) for j in range(rows - 1)]
    extra.extend((node, sink, duration) for node, duration in cost.items())
    extra.append((("M", n - 1), sink, ticks))
    vertices = {sink}
    for a, b, delay in (*base, *extra):
        outgoing[a].append((b, delay))
        incoming[b].append((a, delay))
        vertices.update((a, b))
    todo = deque(v for v in vertices if not incoming[v])
    degrees = {v: len(incoming[v]) for v in vertices}
    release = dict.fromkeys(vertices, 0)
    order = []
    while todo:
        node = todo.popleft()
        order.append(node)
        for successor, lag in outgoing[node]:
            release[successor] = max(release[successor], release[node] + lag)
            degrees[successor] -= 1
            if degrees[successor] == 0:
                todo.append(successor)
    assert len(order) == len(vertices)
    offset = {sink: 0}
    for node in reversed(order[:-1]):
        offset[node] = max(lag + offset[successor] for successor, lag in outgoing[node])
    tail = {node: offset[node] - duration for node, duration in cost.items()}
    bound = release[sink]
    for earliest, residual in product({release[node] for node in cost}, set(tail.values())):
        includes = [cost[node] for node in cost if release[node] >= earliest and tail[node] >= residual]
        if includes:
            bound = max(bound, earliest + sum(includes) + residual)
    return bound


def validate_trace(source, schedule, config):
    paths = source["paths"]
    budget = schedule["capacity"]
    recorded, = (r for r in source["records"]
                 if r["row_budget"] == budget and r["panel_budget"] == config["retained_panels"])
    trace = schedule["trace"]
    positions = [0 for _ in paths]
    assert len(trace) == sum(map(len, paths))
    loads = 0
    expected = []
    if schedule["mode"] == "minimum_loads":
        mask = 0
        for row, ending in recorded["trace"]:
            key = paths[row][positions[row]]
            miss = mask & (1 << key) == 0
            expected.append([row, miss])
            positions[row] += 1
            mask = ending
        assert trace == expected
        loads = recorded["optimum"]
    else:
        visited = []
        for start in range(0, len(paths), budget):
            indices = range(start, min(start + budget, len(paths)))
            for step in range(max(len(paths[row]) for row in indices)):
                visited.extend(row for row in indices if step < len(paths[row]))
        assert [row for row, _ in trace] == visited

        # A hit completes one interval between successive requests to that
        # panel. With one retained panel, the intervals cannot overlap.
        stream = []
        for row in visited:
            stream.append(paths[row][positions[row]])
            positions[row] += 1
        endpoints = {}
        intervals = []
        for at, panel in enumerate(stream):
            if panel in endpoints:
                intervals.append((endpoints[panel], at))
            endpoints[panel] = at
        end = 0
        for left, right in intervals:
            if left >= end:
                end = right
                loads += 1
        loads = len(stream) - loads
        assert loads == recorded["baseline"]
        hit_end = 0
        previous = {}
        for at, (panel, (_, miss)) in enumerate(zip(stream, trace, strict=True)):
            if not miss:
                assert panel in previous and previous[panel] >= hit_end
                hit_end = at
            previous[panel] = at
    assert sum(miss for _, miss in trace) == schedule["loads"] == loads


def group_outcomes(records, rules, counts, totals, examples):
    heads = defaultdict(dict)
    for case in records:
        for sched in case["schedules"]:
            cap, ticks, mode = sched["capacity"], sched["matrix_ticks"], sched["mode"]
            label = f"{case['k']}/{case['menu']}/{cap}/{ticks}/{mode}"
            row = heads[tuple(case["head"]), case["k"], cap, ticks]
            row[case["menu"], mode] = sched
            totals[label + "/loads"] += sched["loads"]
            if sched["done"] is not None:
                totals[label + "/finish"] += sched["done"]
            else:
                totals[label + "/infeasible"] += 1
    for (head, k, cap, ticks), records in heads.items():
        ind = records.get(("individual", "minimum_loads"))
        shared = records.get(("shared", "minimum_loads"))
        if ind is not None and shared is not None and None not in (ind["done"], shared["done"]):
            if (ind["loads"] - shared["loads"]) * (ind["done"] - shared["done"]) < 0:
                counts["panel_load_ranking_reversals"] += 1
                examples.setdefault(f"lowering_at_{ticks}",
                                    dict(head=head, k=k, capacity=cap, individual=ind, shared=shared))

        for menu in ("bf16", "individual", "shared"):
            minimum = records.get((menu, "minimum_loads"))
            fixed = records.get((menu, "fixed_groups"))
            if minimum is not None and fixed is not None and None not in (minimum["done"], fixed["done"]):
                if minimum["loads"] < fixed["loads"] and minimum["done"] > fixed["done"]:
                    counts["minimum_load_trace_loses"] += 1
                    for trace in (minimum, fixed):
                        graph = prepare_graph(trace["trace"], cap, ticks, rules)
                        best, checked = exhaustive(graph)
                        assert best == trace["done"]
                        counts["counterexample_exhaustive_cases"] += 1
                        counts["counterexample_exhaustive_orders"] += checked
                    examples.setdefault(f"issue_order_at_{ticks}", dict(head=head, k=k, capacity=cap,
                                                                        menu=menu, minimum=minimum, fixed=fixed))
                if minimum["loads"] == fixed["loads"] and minimum["done"] != fixed["done"]:
                    counts["equal_load_distinct_finish"] += 1
                    examples.setdefault(f"equal_load_at_{ticks}", dict(head=head, k=k, capacity=cap,
                                                                       menu=menu, minimum=minimum, fixed=fixed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    rules = json.loads(PROTOCOL.read_bytes())
    summary = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))
    with ZipFile(ARCHIVE) as archive:
        source = json.loads(gzip.decompress(archive.read("summary.json.gz")))["attention"]
    counts, totals, examples = Counter(), Counter(), {}
    for case, record in zip(source, summary, strict=True):
        for key in ("head", "k", "menu"):
            assert case[key] == record[key]
        axes = product(rules["unfinished_rows"], rules["matrix_ticks"], ("minimum_loads", "fixed_groups"))
        for (cap, ticks, mode), schedule in zip(axes, record["schedules"], strict=True):
            assert (schedule["capacity"], schedule["matrix_ticks"], schedule["mode"]) == (cap, ticks, mode)
            validate_trace(case, schedule, rules)
            graph = prepare_graph(schedule["trace"], cap, ticks, rules)
            if schedule["actions"] is not None:
                done, nodes = completion(graph, schedule["actions"])
                assert done is not None and done == schedule["done"]
                assert done >= max(sum(graph[1].values()), graph[2] * ticks + rules["return_ticks"])
                cut_bound = release_tail_bound(graph, ticks, rules)
                assert done >= cut_bound
                counts["attains_release_tail_floor"] += done == cut_bound
                counts["release_tail_improves_resource_floor"] += cut_bound > max(
                    sum(graph[1].values()), graph[2] * ticks + rules["return_ticks"])
                counts["schedule_witnesses"] += 1
                counts["checked_nodes"] += nodes
                counts["attains_resource_floor"] += done == max(sum(graph[1].values()),
                                                               graph[2] * ticks + rules["return_ticks"])
            else:
                assert schedule["done"] is None
                counts["reported_infeasible"] += 1
            if graph[2] <= 12 or schedule["done"] is None:
                optimum, checked = exhaustive(graph)
                assert optimum == schedule["done"]
                counts["exhaustive_cases"] += 1
                counts["exhaustive_link_orders"] += checked
    group_outcomes(summary, rules, counts, totals, examples)
    result = {"counts": counts, "totals": totals, "samples": examples}
    (target / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(counts, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
