"""Audit topological, numerical and ordered service restrictions on route groups."""

import argparse
from functools import lru_cache
import gzip
from itertools import product
import json
from pathlib import Path

from gemm_receiver_route_selection import graph as gemm_graph
from learned_receiver_route_selection import regions
from learned_route_coupling import dataset as gemm_dataset
from receiver_route_objective import check_materialized, compile_receiver, enumerate_scores
from route_partition_budget import compare_partitions
from route_partition_feedback import controls as feedback_controls, menu as feedback_menu
from route_partition_service import controls as service_controls, schedule_menu
from route_partition_topology import adjacency, assignment_menu, controls, labels_agree, minimum_capacity
from route_partition_window_audit import audit as window_audit


WIDTH = 8
ORDERS = (tuple(range(WIDTH)), (0, 4, 1, 5, 2, 6, 3, 7))
CAPS = (2, 3, 4, 8)
DIVISORS = (32, 64, 128, 256, 512)


@lru_cache(maxsize=4)
def topology(edges):
    graph = adjacency(WIDTH, edges)
    unit = (1,) * WIDTH
    layouts, menu = assignment_menu(graph, edges, unit)
    for labels, options in menu.items():
        assert all(labels_agree(labels, group) for _, group in options)
        assert minimum_capacity(graph, edges, labels, unit) == (options[0][0] if options else None)
    capacities = {labels: options[0][0] if options else None for labels, options in menu.items()}
    return layouts, menu, capacities


@lru_cache(maxsize=48)
def times(edges, durations, capacity, paces):
    _, programs, _ = topology(edges)
    result = []
    switch = max(1, min(durations) // 4)
    for index, order in enumerate(ORDERS):
        for pace, retained in product(paces, (2, 4)):
            gap = max(1, min(durations) * pace // 4)
            open_, allowed = schedule_menu(programs, durations, order, gap, switch, capacity, retained)
            result.append(dict(order=index, gap=gap, switch=switch, retained=retained,
                               cap=capacity, free=open_, forest=allowed))
    return result


def best_rows(rows, bound, candidates, key):
    eligible = (row for row in rows if row[1] <= bound and candidates(row))
    item = min(eligible, key=key, default=None)
    return None if item is None else key(item)


def compare(work, tiles, graph, values, activation):
    reference, *modes = values if activation == "identity" else tuple([max(0, v) for v in x] for x in values)
    receiver = compile_receiver(reference, modes, tiles, graph)
    check_materialized(reference, modes, tiles, graph, receiver)
    norm, unary, pairs, _ = receiver
    edges = tuple((i, j) for i, j, _, _ in graph)
    _, _, capacity = topology(edges)
    _, feedback = feedback_menu(edges, WIDTH)
    switch = max(1, min(work) // 4)
    options = list(enumerate_scores(work, unary, pairs, switch))
    fixed = lambda row: len(set(row[2])) == 1
    budgets, schedules, expanded, cut_tradeoff = [], [], [], []
    profiles = times(edges, work, 3, (2, 4))
    wider = times(edges, work, 4, (1, 2, 4)) + times(edges, work, 8, (1, 2, 4))
    for divisor in DIVISORS:
        limit = norm // divisor**2
        ideal = best_rows(options, limit, lambda _: True, lambda row: row[0])
        base = best_rows(options, limit, fixed, lambda row: row[0])
        caps = {cap: best_rows(options, limit, lambda row: fixed(row) or (
            capacity[row[2]] is not None and capacity[row[2]] <= cap), lambda row: row[0]) for cap in CAPS}
        for cap, pin_count in product((2, 3, 4), (1, 2)):
            best = best_rows(options, limit, lambda row: fixed(row) or any(
                n <= cap and p <= pin_count for n, p in feedback[row[2]].items()), lambda row: row[0])
            assert best is None or ideal <= best
            assert caps[cap] is None or (best is not None and best <= caps[cap])
            cut_tradeoff.append(dict(divisor=divisor, cap=cap, pins=pin_count, work=best))
        assert all(value is None or ideal <= value for value in caps.values())
        budgets.append(dict(divisor=divisor, ideal=ideal, fixed=base, caps=caps))
        for profile in profiles + wider:
            free, forest = profile["free"], profile["forest"]
            flex = best_rows(options, limit, lambda row: row[2] in free, lambda row: free[row[2]])
            feasible = best_rows(options, limit, lambda row: row[2] in forest, lambda row: forest[row[2]])
            uniform = best_rows(options, limit, lambda row: fixed(row) and row[2] in free, lambda row: free[row[2]])
            assert feasible is None or (flex is not None and flex[0] <= feasible[0])
            assert uniform is None or (feasible is not None and feasible[0] <= uniform[0])
            record = dict(divisor=divisor, order=profile["order"], gap=profile["gap"],
                          retained=profile["retained"], ideal=flex, forest=feasible, fixed=uniform)
            if profile["cap"] == 3:
                schedules.append(record)
            else:
                expanded.append(dict(cap=profile["cap"], **record))
    return dict(activation=activation, budgets=budgets, schedules=schedules, expanded=expanded,
                cut_tradeoff=cut_tradeoff, exact_budgets=compare_partitions(unary, pairs, work, switch, options))


def convolution():
    rows = []
    for operator, region, work, tiles, edges, values in regions():
        cases = [compare(work, tiles, edges, values, activation) for activation in ("identity", "relu")]
        rows.append(dict(operator=operator, region=region, work=work, cases=cases))
    assert len(rows) == 232 and len({row["operator"] for row in rows}) == 45
    return rows


def projection():
    _, _, _, reference, outputs, identity = gemm_dataset()
    positions, edges = gemm_graph()
    rows = []
    for i in range(0, len(reference), WIDTH):
        first, second = zip(*outputs[i:i + WIDTH], strict=True)
        values = tuple(tuple(a for row in mode for a in row)
                       for mode in (reference[i:i + WIDTH], first, second))
        cases = [compare(work, positions, edges, values, activation)
                 for work, activation in product(((3, 3), (3, 6)), ("identity", "relu"))]
        rows.append(dict(cohort=i // WIDTH, cases=[dict(work=work, **case)
                         for work, case in zip(((3, 3), (3, 3), (3, 6), (3, 6)), cases, strict=True)]))
    assert len(rows) == 6
    return dict(capture=identity, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    edges = tuple((i, j) for i, j, _, _ in gemm_graph()[1])
    layouts, _, caps = topology(edges)
    structural = dict(layouts=len(layouts), max_groups=max(max(group) + 1 for group in layouts),
                      admissible=sum(v is not None for v in caps.values()),
                      within={cap: sum(v is not None and v <= cap for v in caps.values()) for cap in CAPS})
    assert structural["max_groups"] == 3
    report = dict(controls=controls(), service_controls=service_controls(), topology=structural,
                  convolution=convolution(), gemm=projection(), inversion=window_audit(edges), feedback=feedback_controls(edges, WIDTH))
    target.mkdir(parents=True, exist_ok=False)
    (target / "report.json.gz").write_bytes(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))
    print("Verified", len(report["convolution"]), "convolution regions and", len(report["gemm"]["rows"]), "GEMM cohorts.")


if __name__ == "__main__":
    main()
