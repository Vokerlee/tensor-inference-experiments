"""Reevaluate learned routes with fixed source arrival and selectable issue order."""

import argparse
from dataclasses import replace
import gzip
from itertools import product
import json
from pathlib import Path

from gemm_receiver_route_selection import graph as gemm_graph
from learned_receiver_route_selection import regions
from learned_route_coupling import dataset as gemm_dataset
from receiver_route_objective import check_materialized, compile_receiver
from route_order_banked import banked_service, checked_dimensions, neutral_releases
from route_order_catalog import apply_costs, compile_catalog
from route_order_frontier import Service
from route_order_oracle import check_trace, controls
from route_order_repricing import study as reprice
from route_partition_budget import compile_partition


WIDTH = 8
ORDERS = (tuple(range(WIDTH)), (0, 4, 1, 5, 2, 6, 3, 7))
GROUPS = (
    ("singletons", tuple(range(WIDTH))),
    ("spatial-pairs", (0, 0, 1, 1, 2, 2, 3, 3)),
    ("temporal-pairs", (0, 1, 2, 3, 0, 1, 2, 3)),
)
DIVISORS = (32, 64, 128, 256, 512)


def chain(order):
    result = [0] * len(order)
    for i, j in zip(order, order[1:]):
        result[j] = 1 << i
    return tuple(result)


def alternatives(arrival, work, profile="credit2"):
    scale = min(work)
    gap = max(work) + 2 if profile == "paced-gemm" else max(1, scale // 2)
    release = [0] * WIDTH
    for i, vertex in enumerate(ORDERS[arrival]):
        release[vertex] = gap * i
    credits, slots, observation = 2, 1, 0
    receiver = (1, 3) if profile == "paced-gemm" else (max(1, scale // 4), max(1, scale // 2))
    return Service(tuple(release), (1,) * WIDTH, 4, work, receiver,
                   credits, max(1, scale // 8), (max(1, scale // 8), max(1, scale // 4)), slots,
                   observation)


def compare(work, tiles, graph, values, activation, profiles=("credit2",), *,
            banked=None):
    reference, *modes = values if activation == "identity" else tuple([max(0, v) for v in x] for x in values)
    compiled = compile_receiver(reference, modes, tiles, graph)
    norm, unary, pairs, _ = compiled
    check_materialized(reference, modes, tiles, graph, compiled)
    orders = (("raster", chain(ORDERS[0])), ("interleaved", chain(ORDERS[1])),
              ("two-stream", tuple((1 << (i - 1)) if i % 4 else 0 for i in range(WIDTH))))
    rows = []
    scenarios = [(arrival, profile, alternatives(arrival, work, profile))
                 for arrival, profile in product(range(2), profiles)]
    if banked is not None:
        feeder, panels, _ = banked
        scenarios.extend((None, f"banked-{cap}", banked_service(feeder, panels, work, cap))
                         for cap in (65536, 2097152))
        scenarios.extend((None, f"shared-raw-{raw}-{cap}", banked_service(feeder, panels, work, cap, raw))
                         for raw in (262144, 524288) for cap in (65536, 2097152))
        if not profiles:
            baseline = banked_service(feeder, panels, work, 2097152, 524288)
            scenarios.append((None, "shared-free-refill", replace(baseline, refill=(0, 0))))
            if sum(baseline.rhs_sizes) <= baseline.rhs_capacity:
                scenarios.append((None, "shared-warm-rhs", replace(baseline, rhs_initial=3)))
    for name, group in GROUPS:
        grouped_unary, grouped_edges = compile_partition(group, (0, 0), unary, pairs, 0)
        source = tuple(tuple(e for _, e in row) for row in grouped_unary)
        edges = {k: tuple(e for _, e in row) for k, row in grouped_edges.items()}
        for arrival, profile, service in scenarios:
            decisions = []
            for order, constraints in orders:
                compiled = compile_catalog(group, constraints, service)
                frontier = apply_costs(compiled, source, edges)
                check_trace(dict(frontier=frontier), group, constraints, service, source, edges)
                budgets = []
                for div in DIVISORS:
                    accepted = [(coord, trace) for coord, trace in frontier if coord[1] * div**2 <= norm]
                    fastest = min(accepted, key=lambda row: (row[0][0], row[0][2], row[0][1]), default=None)
                    cheapest = min(accepted, key=lambda row: (row[0][2], row[0][0], row[0][1]), default=None)
                    budgets.append(dict(divisor=div, fastest=fastest, least_effort=cheapest))
                counts = {key: compiled[key] for key in ("attempted", "max_labels", "peak_points", "masks")}
                decisions.append(dict(order=order, count=len(frontier), budgets=budgets, **counts))
            free = decisions[-1]["budgets"]
            for row in decisions[:2]:
                for baseline, candidate in zip(row["budgets"], free, strict=True):
                    assert candidate["fastest"] is not None or baseline["fastest"] is None
                    if baseline["fastest"] is not None:
                        assert candidate["fastest"][0][0] <= baseline["fastest"][0][0]
            rows.append(dict(group=name, arrival=arrival, profile=profile, decisions=decisions))
            if profile.startswith(("banked", "shared")):
                rows[-1]["release"] = service.release
                rows[-1]["return_sizes"] = service.result_sizes
                rows[-1]["rhs_sizes"] = service.rhs_sizes
                rows[-1]["rhs_capacity"] = service.rhs_capacity
                if profile.startswith("shared"):
                    rows[-1]["raw_capacity"] = service.capacity
                if banked[2] and name == "singletons":
                    rows[-1]["repriced"] = reprice(group, orders[-1][1], service, norm, source, edges)
    return dict(activation=activation, reference_sse=norm, programs=rows)


def first_output_panel(positions, graph, values, n=128):
    """Project the numerical experiment to exactly one physical output panel."""
    assert all(len(vector) == len(values[0]) for vector in values)
    assert len(values[0]) % 32 == 0
    width = min(32 * n, len(values[0]))
    selected = [tuple(i for i in row if i < width) for row in positions]
    links = [(i, j, tuple(a for a in left if a < width), tuple(b for b in right if b < width))
             for i, j, left, right in graph]
    assert sorted(i for row in selected for i in row) == list(range(width))
    return selected, links, tuple(vector[:width] for vector in values)


def convolution():
    dimensions = checked_dimensions()
    rows, physical = [], []
    for operator, region, work, tiles, edges, values in regions():
        channels, panels = dimensions[operator]
        feeder = neutral_releases(channels, False, 1)
        assert feeder is not None
        shared = neutral_releases(channels, True, 2)
        ledger_check = region == 0 and operator in (0, 1, 11, 12, 22, 44)
        cases = [compare(work, tiles, edges, values, name, banked=(feeder, panels, ledger_check))
                 for name in ("identity", "relu")]
        readback = {k: v for k, v in feeder.items() if k != "footprints"}
        shared_readback = None if shared is None else {k: v for k, v in shared.items() if k != "footprints"}
        rows.append(dict(operator=operator, region=region, work=work, cases=cases, feeder=readback,
                         shared_feeder=shared_readback))
        if region == 0:
            local, graph, output = first_output_panel(tiles, edges, values)
            assert all(value % panels == 0 for value in work)
            units = tuple(value // panels for value in work)
            cases = [compare(units, local, graph, output, name, profiles=(), banked=(feeder, 1, ledger_check))
                     for name in ("identity", "relu")]
            physical.append(dict(operator=operator, active_outputs=len(output[0]) // 32,
                                 work=units, cases=cases, feeder=readback))
    assert len(physical) == 45
    return rows, physical


def projection():
    _, _, _, reference, outputs, identity = gemm_dataset()
    positions, edges = gemm_graph()
    rows = []
    for i in range(0, len(reference), WIDTH):
        first, second = zip(*outputs[i:i + WIDTH], strict=True)
        values = tuple(tuple(a for row in mode for a in row)
                       for mode in (reference[i:i + WIDTH], first, second))
        rows.append(dict(cohort=i // WIDTH, cases=[compare((3, 3), positions, edges, values, name,
                                                          profiles=("credit2", "paced-gemm"))
                                                  for name in ("identity", "relu")]))
    return dict(capture=identity, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    test = controls()
    full, panels = convolution()
    result = dict(controls=test, convolution=full, physical_n128_panels=panels, gemm=projection())
    assert len(result["convolution"]) == 232 and len(result["gemm"]["rows"]) == 6
    target.mkdir(parents=True, exist_ok=False)
    (target / "report.json.gz").write_bytes(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
    print("Verified", len(result["convolution"]), "convolution and", len(result["gemm"]["rows"]), "GEMM replays.")


if __name__ == "__main__":
    main()
