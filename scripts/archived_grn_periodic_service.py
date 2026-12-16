"""Certify repeated cohort throughput from finite-memory dependency cycles."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from archived_grn_observer_service import PROTOCOL as TIMED, joined_cases, observation_times
from archived_grn_selective_directions import affordable, divide_up


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/archived-grn-periodic-service-20261216/protocol.json"
INGRESS, OBSERVE, MATRIX, RETURN = range(4)
STAGES = 4


def ordered_controls(protocol):
    timed = json.loads(TIMED.read_bytes())
    grouped = defaultdict(list)
    for row in joined_cases(timed):
        block, _, tolerance, cap, *_ = row
        if tolerance in protocol["tolerance_divisors"] and cap in protocol["direction_caps"]:
            grouped[block, tolerance, cap].append(row)
    for key, cases in sorted(grouped.items()):
        assert len(cases) == 3
        for profile in protocol["profiles"]:
            for link in protocol["return_ticks"]:
                offer = offers(cases, profile, link, protocol, timed)
                for raw, result in product(protocol["raw_credits"], protocol["result_credits"]):
                    yield [*key, profile["label"], link, raw, result], offer


def offers(cases, profile, link, protocol, timed):
    issue = timed["issue_ticks"]
    ingress = divide_up(protocol["source_bytes_per_cohort"] * issue, profile["producer_bytes"])
    options = []
    for _, positions, _, cap, budget, rows, trace in cases:
        n = len(positions)
        eager, setup, reveals = observation_times((0,) * n, trace, cap, profile["scalar_units"],
                                                   profile["observer_read_bytes"], timed)
        guided = reveals[-1][0] if reveals else setup
        saved = len(affordable([row[str(cap)] for row in rows], budget))
        options.append({"wide": (ingress, 0, 3 * n * issue, n * link),
                        "guided": (ingress, guided, (3 * n - saved) * issue, n * link),
                        "eager": (ingress, eager, (3 * n - saved) * issue, n * link)})
    return options


@lru_cache(maxsize=None)
def graph(phases, raw, result):
    # Each edge carries the service of its source vertex and a period delay.
    edges = []

    def edge(phase, source, target, distance, kind):
        relative = phase - distance
        src = (relative % phases) * STAGES + source
        dst = phase * STAGES + target
        edges.append((src, dst, -(relative // phases), kind))

    for phase in range(phases):
        for stage in range(STAGES):
            edge(phase, stage, stage, 1, "server")
        for stage in range(STAGES - 1):
            edge(phase, stage, stage + 1, 0, "precedence")
        edge(phase, MATRIX, INGRESS, raw, "raw_credit")
        if result is not None:
            edge(phase, RETURN, MATRIX, result, "result_credit")
    adjacency = [[] for _ in range(phases * STAGES)]
    for i, (src, dst, delay, _) in enumerate(edges):
        adjacency[src].append((i, dst, delay))

    def simple_cycles(root, vertex, seen, route, delay):
        for edge_index, target, offset in adjacency[vertex]:
            if target == root:
                assert delay + offset > 0
                yield (*route, edge_index), delay + offset
            elif target > root and target not in seen:
                yield from simple_cycles(root, target, seen | {target}, (*route, edge_index), delay + offset)

    cycles = []
    for vertex in range(len(adjacency)):
        for cycle, delay in simple_cycles(vertex, vertex, {vertex}, (), 0):
            cycles.append((cycle, delay, tuple(edges[i][0] for i in cycle)))
    return tuple(edges), tuple(cycles)


def rate(services, raw, result):
    phases = len(services)
    durations = tuple(value for cohort in services for value in cohort)
    edges, cycles = graph(phases, raw, result)
    best_weight, best_delay = -1, 1
    best_route = ()
    critical = set()
    for route, delay, sources in cycles:
        weight = sum(durations[src] for src in sources)
        comparison = weight * best_delay - best_weight * delay
        if comparison < 0:
            continue
        if comparison > 0:
            best_weight, best_delay, best_route = weight, delay, route
            critical.clear()
        kinds = {edges[i][3] for i in route}
        credits = kinds & {"raw_credit", "result_credit"}
        critical.update(credits or {"server"})
    drift = Fraction(best_weight, best_delay)
    potential = [0] * len(durations)
    weights = [(a, b, durations[a] * drift.denominator - d * drift.numerator) for a, b, d, _ in edges]
    for _ in range(len(potential)):
        changed = False
        for src, dst, w in weights:
            if potential[dst] < potential[src] + w:
                potential[dst] = potential[src] + w
                changed = True
        if not changed:
            break
    else:
        raise AssertionError("Cycle-ratio bound cannot satisfy the event graph")
    return {"drift": [drift.numerator, drift.denominator], "cycle": [list(edges[i][:3]) for i in best_route],
            "potential": potential, "critical": sorted(critical)}


def drain(services, raw, result, checkpoints):
    finish = []
    for i in range(max(checkpoints)):
        ingress, observer, matrix, link = services[i % len(services)]
        previous = finish[i - 1] if i else (0, 0, 0, 0)
        written = max(previous[INGRESS], finish[i - raw][MATRIX] if i >= raw else 0) + ingress
        observed = max(written, previous[OBSERVE]) + observer
        release = finish[i - result][RETURN] if result is not None and i >= result else 0
        computed = max(observed, previous[MATRIX], release) + matrix
        returned = max(computed, previous[RETURN]) + link
        finish.append((written, observed, computed, returned))
    return [finish[count - 1][RETURN] for count in checkpoints]


def evaluate(options, raw, result, checkpoints):
    n = len(options)
    modes = [*product(("wide", "guided"), repeat=n), ("eager",) * n]
    choices = []
    for pattern in modes:
        service = [menu[mode] for mode, menu in zip(pattern, options, strict=True)]
        bound = rate(service, raw, result)
        finite = drain(service, raw, result, checkpoints)
        choices.append(bound | {"modes": list(pattern), "drained": finite})
    selectable = choices[:-1]
    steady = min(range(len(selectable)), key=lambda i: (Fraction(*choices[i]["drift"]), choices[i]["drained"][1], i))
    short = min(range(len(selectable)), key=lambda i: (choices[i]["drained"][1], Fraction(*choices[i]["drift"]), i))
    return {"choices": choices, "steady": steady, "short": short}


def totals_for(cases):
    totals = Counter()
    for case in cases:
        choices = case["choices"]
        wide, all_guided = choices[0], choices[-2]
        best, short = choices[case["steady"]], choices[case["short"]]
        totals["guided_beats_wide_period"] += Fraction(*all_guided["drift"]) < Fraction(*wide["drift"])
        totals["best_beats_wide_period"] += Fraction(*best["drift"]) < Fraction(*wide["drift"])
        totals["best_uses_mixed_modes"] += len(set(best["modes"])) > 1
        totals["short_loses_steady"] += Fraction(*short["drift"]) > Fraction(*best["drift"])
        totals["best_loses_short"] += best["drained"][1] > short["drained"][1]
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    cases = []
    for settings, options in ordered_controls(protocol):
        raw_slots, result_slots = settings[-2:]
        case = evaluate(options, raw_slots, result_slots, protocol["drained_cohorts"])
        cases.append({"settings": settings, "offers": options} | case)
    target.mkdir(parents=True, exist_ok=False)
    result = {"protocol_sha256": sha256(raw).hexdigest(), "cases": cases, "totals": totals_for(cases)}
    (target / "summary.json.gz").write_bytes(gzip.compress(json.dumps(result, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"service_cases": len(cases), "totals": result["totals"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
