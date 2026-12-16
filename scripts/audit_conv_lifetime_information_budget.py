"""Verify scenario optima and safe schedule libraries by distinct scalar replays."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_conv_cohort_service import frozen_root, rebuild_cohorts, reduced_modes
from audit_conv_release_overhead_budgets import EMPTY, graph_tile, old_records, witness_time


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-lifetime-information-budget-20261216/protocol.json"


def enumerate_times(group, release, scenario, case, baseline):
    available = [list(product(reduced_modes(item, release["choices"]), (False, True))) for item in group]
    values = set()
    cap, rate, slots = case["cap"], case["rate"], release["input_slots"]

    def visit(depth, states):
        if not any(state[6] <= baseline for state in states):
            return
        if depth == len(group):
            values.add(tuple(state[6] for state in states))
            return
        for mode, refine in available[depth]:
            plan = group[depth]["plans"][mode]
            new = tuple(graph_tile(state, mode, plan, refine, cap, slots, rate, acquire, notice)
                        for state, (acquire, notice) in zip(states, scenario, strict=True))
            visit(depth+1, new)

    visit(0, (EMPTY,)*len(scenario))
    return values


def min_cover(values, pointwise, baseline, regret, charge, target):
    """Breadth-first search over sets of covered scenarios."""
    choices = set()
    for times in values:
        bits = sum(1 << i for i, achieved in enumerate(times)
                   if achieved+charge <= min(baseline, pointwise[i]+regret))
        choices.add(bits & target)
    reachable = {0}
    seen = {0}
    for size in range(1, target.bit_count()+1):
        next_sets = {covered | bits for covered in reachable for bits in choices}
        if target in next_sets:
            return size
        reachable = next_sets - seen
        if not reachable:
            break
        seen.update(reachable)
    return None


def verify_library(group, library, case, release, scenarios, target, best, regret, charge):
    covered = 0
    for chosen in library:
        assert chosen["mask"] and not chosen["mask"] & ~target
        numeric = [witness_time(group, chosen["sequence"], case["cap"], release["input_slots"],
                                case["rate"], acquire, notice)
                   for acquire, notice in scenarios]
        assert numeric == chosen["times"]
        for i, time in enumerate(numeric):
            if chosen["mask"] & (1 << i):
                assert time+charge <= min(case["baseline"], best[i]+regret)
        covered |= chosen["mask"]
    assert covered == target


def check_optimum(values, targets, width, library, charge, before, best, upper):
    def feasible(regret):
        sizes = [min_cover(values, best, before, regret, charge, target) for target in targets]
        return all(size is not None and size <= width for size in sizes)

    if library is None:
        assert not feasible(upper)
    else:
        at = library["regret"]
        assert library["charge"] == charge and 0 <= at <= upper
        assert feasible(at)
        if at:
            assert not feasible(at-1)


def check_case(group, case, historical, release, scenarios, query):
    out = case["result"]
    by_layout = {(item["limits"][1], tuple(item["rate"]), item["limits"][2]): item["result"]["best"]
                 for item in historical["tested"]}
    before = min(row["last"] for row in by_layout[case["cap"], tuple(case["rate"]), "whole"].values())
    free = min(row["last"] for row in by_layout[case["cap"], tuple(case["rate"]), "both"].values())
    assert (case["baseline"], case["free"]) == (before, free)
    if before == free:
        values = {(before,)*len(scenarios)}
    else:
        values = enumerate_times(group, release, scenarios, case, before)
    pointwise = [min(row[i] for row in values) for i in range(len(scenarios))]
    assert out["optimum"] == pointwise and out["distinct"] == len(values)
    target = (1 << len(scenarios))-1
    bound = max(before-x for x in pointwise)
    static = out["static"]["regret"]
    check_optimum(values, [target], 1, out["static"], 0, before, pointwise, bound)
    check_optimum(values, [target], 2, out["one_bit"], 0, before, pointwise, static)
    check_optimum(values, [target], 2, out["paid_bit"], query, before, pointwise, static)
    for name in ("static", "one_bit", "paid_bit"):
        item = out[name]
        if item is not None:
            assert len(item["library"]) <= (1 if name == "static" else 2)
            verify_library(group, item["library"], case, release, scenarios, target, pointwise,
                           item["regret"], item["charge"])
    for name, field in (("acquire_bit", 0), ("notice_bit", 1)):
        mask_zero = sum(1 << i for i, pair in enumerate(scenarios) if pair[field] == 0)
        targets = [mask_zero, target ^ mask_zero]
        item = out[name]
        check_optimum(values, targets, 1, item, 0, before, pointwise, static)
        assert len(item["library"]) == 2
        for part, cell in zip(item["library"], targets, strict=True):
            verify_library(group, [part], case, release, scenarios, cell, pointwise, item["regret"], 0)

    assert [option["regret"] for option in out["menu_sizes"]] == [0, 1, 3]
    for option in out["menu_sizes"]:
        assert len(option["library"]) == min_cover(values, pointwise, before, option["regret"], 0, target)
        verify_library(group, option["library"], case, release, scenarios, target, pointwise, option["regret"], 0)

    paid = out["paid_bit"]["regret"] if out["paid_bit"] else static
    return dict(static=static, one_bit=out["one_bit"]["regret"], notice_bit=out["notice_bit"]["regret"],
                acquire_bit=out["acquire_bit"]["regret"], paid_bit=paid,
                optimal_library=len(out["menu_sizes"][0]["library"]),
                one_slot_library=len(out["menu_sizes"][1]["library"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    prior = (ROOT / spec["overhead_protocol"]).read_bytes()
    assert sha256(prior).hexdigest() == spec["overhead_protocol_sha256"]
    release, archived, parent = old_records(json.loads(prior))
    groups = rebuild_cohorts(frozen_root(parent), parent["cohort_size"])
    totals = Counter()
    libraries = Counter()
    witnesses = {}
    grid = list(product(release["result_budget_bytes"], parent["rates"]))
    for record, old, rows in zip(report["cohorts"], archived["cohorts"], groups, strict=True):
        assert record["keys"] == old["keys"] == [row["key"] for row in rows] and record["family"] == old["family"]
        for case, (cap, rate) in zip(record["cases"], grid, strict=True):
            assert (case["cap"], case["rate"]) == (cap, rate)
            outcome = check_case(rows, case, old, release, spec["scenarios"], spec["query_cost"])
            totals["settings"] += 1
            totals["open_at_zero"] += case["free"] < case["baseline"]
            totals["static_has_regret"] += outcome["static"] > 0
            totals["one_slot_needs_multiple"] += outcome["one_slot_library"] > 1
            libraries[outcome["optimal_library"]] += 1
            for name in ("one_bit", "notice_bit", "acquire_bit", "paid_bit"):
                gain = outcome["static"]-outcome[name]
                totals[f"{name}_improves"] += gain > 0
                if gain > witnesses.get(name, {"gain": 0})["gain"]:
                    witnesses[name] = dict(gain=gain, cap=cap, rate=rate, keys=record["keys"],
                                           family=record["family"], outcomes=outcome, baseline=case["baseline"],
                                           optimum=case["result"]["optimum"])
    result = dict(counts=dict(totals), exact_menu_counts=dict(libraries), witnesses=witnesses, cohorts=len(groups))
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
