"""Synthesize a small safe schedule library over uncertain buffer service prices."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from conv_cohort_service import cohorts
from conv_format_lifetimes import frozen, records
from conv_release_overhead_budgets import State, advance, distinct_plans


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-lifetime-information-budget-20261216/protocol.json"


def evaluate(clock, price):
    return max(value+i*price for i, value in enumerate(clock) if value is not None)


def catalog(group, modes, cap, slots, rate, scenarios, baseline):
    prices = list(dict.fromkeys(a for a, _ in scenarios))
    positions = [prices.index(a) for a, _ in scenarios]
    choices = [tuple(product(distinct_plans(item, modes), (False, True))) for item in group]
    values = {}

    def visit(depth, states, sequence, partial):
        if any(value <= baseline for value in partial):
            if depth == len(group):
                values.setdefault(partial, sequence)
                return
            for plan, refine in choices[depth]:
                after = tuple(advance(state, plan, refine, cap, slots, rate, acquire)
                              for state, acquire in zip(states, prices, strict=True))
                times = tuple(evaluate(after[i].vector, notice)
                              for i, (_, notice) in zip(positions, scenarios, strict=True))
                visit(depth+1, after, (*sequence, (plan[0], refine)), times)

    visit(0, tuple(State() for _ in prices), (), (0,)*len(scenarios))
    return values


def masks(values, optimum, baseline, regret, charge):
    result = {}
    for value, sequence in values.items():
        covered = sum(1 << i for i, time in enumerate(value)
                      if time+charge <= min(baseline, optimum[i]+regret))
        if covered:
            result.setdefault(covered, dict(times=value, sequence=sequence))
    return result


def cover(entries, target):
    """Minimum library that covers the declared scenario set."""
    covered_by = {0: ()}
    for bits, item in entries.items():
        for prior, chosen in list(covered_by.items()):
            union = prior | (bits & target)
            if union == prior:
                continue
            if union not in covered_by or len(covered_by[union]) > len(chosen)+1:
                covered_by[union] = (*chosen, dict(item, mask=bits & target))
    return covered_by.get(target)


def minimize(values, optimum, baseline, targets, maximum_plans, charge, bound):
    def feasible(regret):
        entries = masks(values, optimum, baseline, regret, charge)
        choices = [cover(entries, target) for target in targets]
        if all(choice is not None and len(choice) <= maximum_plans for choice in choices):
            return [item for choice in choices for item in choice]
        return None

    if feasible(bound) is None:
        return None
    low, high = 0, bound
    while low < high:
        middle = (low+high)//2
        if feasible(middle) is None:
            low = middle+1
        else:
            high = middle
    return dict(regret=low, library=feasible(low), charge=charge)


def split_masks(scenarios, coordinate):
    return [sum(1 << i for i, pair in enumerate(scenarios) if bool(pair[coordinate]) == state)
            for state in (False, True)]


def solve(values, scenarios, baseline, charge):
    optimum = [min(value[i] for value in values) for i in range(len(scenarios))]
    target = (1 << len(scenarios))-1
    bound = max(baseline-time for time in optimum)
    static = minimize(values, optimum, baseline, [target], 1, 0, bound)
    assert static is not None
    result = dict(optimum=optimum, static=static, distinct=len(values))
    result["one_bit"] = minimize(values, optimum, baseline, [target], 2, 0, static["regret"])
    result["notice_bit"] = minimize(values, optimum, baseline, split_masks(scenarios, 1), 1, 0, static["regret"])
    result["acquire_bit"] = minimize(values, optimum, baseline, split_masks(scenarios, 0), 1, 0, static["regret"])
    result["paid_bit"] = minimize(values, optimum, baseline, [target], 2, charge, static["regret"])
    libraries = []
    for regret in (0, 1, 3):
        choice = cover(masks(values, optimum, baseline, regret, 0), target)
        assert choice is not None
        libraries.append(dict(regret=regret, library=choice))
    result["menu_sizes"] = libraries
    return result


def read_inputs(protocol):
    overhead = json.loads(frozen(protocol, "overhead_protocol"))
    release = json.loads(frozen(overhead, "release_protocol"))
    previous = records(frozen(overhead, "release_evidence"))
    assert previous["protocol_sha256"] == overhead["release_protocol_sha256"]
    parent = json.loads(frozen(release, "cohort_protocol"))
    frozen(parent, "tile_protocol")
    grid = records(frozen(parent, "tile_evidence"))
    return release, previous, parent, grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    release, prior, parent, grid = read_inputs(spec)
    result = []
    for group, old in zip(cohorts(grid["cases"], parent["cohort_size"]), prior["cohorts"], strict=True):
        assert [row["key"] for row in group] == old["keys"]
        indexed = {(case["limits"][1], tuple(case["rate"]), case["limits"][2]): case["result"]["best"]
                   for case in old["tested"]}
        cases = []
        for cap, rate in product(release["result_budget_bytes"], parent["rates"]):
            before = min(indexed[cap, tuple(rate), "whole"].values(), key=lambda score: score["last"])
            baseline = before["last"]
            free = min(item["last"] for item in indexed[cap, tuple(rate), "both"].values())
            if baseline == free:
                available = {(baseline,)*len(spec["scenarios"]): tuple((mode, False) for mode in before["modes"])}
            else:
                available = catalog(group, release["choices"], cap, release["input_slots"],
                                    rate, spec["scenarios"], baseline)
            cases.append(dict(cap=cap, rate=rate, baseline=baseline, free=free,
                              result=solve(available, spec["scenarios"], baseline, spec["query_cost"])))
        result.append(dict(keys=old["keys"], family=old["family"], cases=cases))
    args.output.mkdir(exist_ok=False, parents=True)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cohorts=result)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode()+b"\n", mtime=0))
    print("Computed convolution schedule libraries for", len(result), "cohorts", flush=True)


if __name__ == "__main__":
    main()
