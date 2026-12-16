"""Invert symbolic receiver-credit timing into an exact overhead budget."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from conv_cohort_service import cohorts
from conv_format_lifetimes import frozen, records
from conv_result_release_granularity import distinct_plans, space_at


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-release-overhead-budgets-20261216/protocol.json"
ZERO = (0,)


def max_clock(*clocks):
    terms = [None] * max(map(len, clocks))
    for clock in clocks:
        for index, value in enumerate(clock):
            if value is not None and (terms[index] is None or value > terms[index]):
                terms[index] = value
    return tuple(terms)


def delay(clock, slots, releases=0):
    return (None,)*releases + tuple(None if t is None else t+slots for t in clock)


def release_budget(clock, deadline):
    """Limit the additive release price on every producer-to-output path."""
    bound = None
    for slope, intercept in enumerate(clock):
        if intercept is None:
            continue
        if intercept > deadline:
            return -1
        if slope:
            ceiling = (deadline-intercept)//slope
            bound = ceiling if bound is None else min(bound, ceiling)
    return bound


@dataclass(frozen=True)
class State:
    bank: tuple = ZERO
    transform: tuple = ZERO
    launch: tuple | None = None
    commits: tuple = ()
    matrix: tuple = ZERO
    link: tuple = ZERO
    vector: tuple = ZERO
    frees: tuple = ()
    releases: tuple = ()


def free_clock(records, capacity, amount):
    wait = space_at(records, capacity, amount)
    return wait if isinstance(wait, tuple) else ZERO


def advance(state, plan, refine, capacity, slots_in, rate, acquire):
    mode, durations, deadlines, targets = plan
    latency, interval, slots, matrix, prepare, inverse = rate
    wino = mode == "winograd"
    bank = delay(max_clock(state.bank, state.frees[-slots_in] if len(state.frees) >= slots_in else ZERO), 16)
    transform = delay(max_clock(state.transform, bank), prepare) if wino else state.transform
    ready = transform if wino else bank
    amount = 10240 if wino else (512 if refine else 2048)
    releases = list(state.releases)
    timestamp = max_clock(ready, state.matrix, free_clock(releases, capacity, amount))
    launch, commits = state.launch, list(state.commits)
    link, vector = state.link, state.vector
    target_set = set(targets)
    job = 0
    for cut, duration in enumerate(durations):
        if refine and not wino and cut-1 in target_set:
            timestamp = delay(max_clock(timestamp, free_clock(releases, capacity, amount)), acquire)
        while job < len(deadlines) and deadlines[job] == cut:
            start = ready if launch is None else max_clock(ready, delay(launch, interval))
            if len(commits) >= slots:
                start = max_clock(start, commits[-slots])
            launch = start
            commits.append(max_clock(timestamp, delay(start, latency), commits[-1] if commits else ZERO))
            job += 1
        if commits:
            timestamp = max_clock(timestamp, commits[-1])
        timestamp = delay(timestamp, duration*matrix)
        if cut not in target_set:
            continue
        link = delay(max_clock(link, timestamp), 2)
        if not wino:
            vector = delay(max_clock(link, vector), 1)
            if refine:
                if cut != targets[-1]:
                    vector = delay(vector, 0, releases=1)
                releases.append((vector, 512))
    assert job == len(deadlines)
    if wino:
        vector = delay(max_clock(link, vector), inverse)
        if refine:
            vector = delay(vector, 0, releases=1)
            releases.append((vector, 8192))
        for site in range(4):
            vector = delay(vector, 1)
            if refine:
                if site < 3:
                    vector = delay(vector, 0, releases=1)
                releases.append((vector, 512))
    if not refine:
        releases.append((vector, amount))
    return State(bank, transform, launch, tuple(commits[-slots:]), timestamp, link, vector,
                 (*state.frees, timestamp), tuple(releases))


def maximize(group, spec, capacity, instructions, rate, acquire, baseline):
    available = [list(distinct_plans(item, spec["choices"])) for item in group]
    best = {key: dict(limit=-1, sequence=[], envelope=[]) for key in ("uniform", "selective")}
    visited = 0

    def visit(depth, state, sequence, direct_rules, winograd_rules):
        nonlocal visited
        if depth == len(group):
            visited += 1
            ceiling = release_budget(state.vector, baseline-1)
            if ceiling == -1:
                return
            assert ceiling is not None  # Any strict improvement needs at least one priced refinement.
            candidate = dict(limit=ceiling, sequence=sequence, envelope=state.vector)
            if ceiling > best["selective"]["limit"]:
                best["selective"] = candidate
            if len(direct_rules) <= 1 and len(winograd_rules) <= 1 and ceiling > best["uniform"]["limit"]:
                best["uniform"] = candidate
            return
        for plan, refine in product(available[depth], (False, True)):
            mode = plan[0]
            updated = advance(state, plan, refine, capacity, instructions, rate, acquire)
            if max(t for t in updated.vector if t is not None) >= baseline:
                continue
            visit(depth+1, updated, (*sequence, (mode, refine)),
                  direct_rules | {refine} if mode != "winograd" else direct_rules,
                  winograd_rules | {refine} if mode == "winograd" else winograd_rules)

    visit(0, State(), (), set(), set())
    return dict(best=best, visited=visited)


def matched_cases(group, record, spec, release_spec):
    assert [tile["key"] for tile in group] == record["keys"] and group[0]["family"] == record["family"]
    layouts = {(case["limits"][1], tuple(case["rate"]), case["limits"][2]): case["result"]["best"]
               for case in record["tested"]}
    result = []
    for capacity, raw_rate in product(release_spec["result_budget_bytes"], spec["rates"]):
        rate = tuple(raw_rate)
        coarse = layouts[capacity, rate, "whole"]
        fine = layouts[capacity, rate, "both"]
        baseline = min(item["last"] for item in coarse.values())
        free = min(item["last"] for item in fine.values())
        assert free <= baseline
        budgets = [maximize(group, release_spec, capacity, release_spec["input_slots"], rate, acquire, baseline)
                   for acquire in spec["acquire_prices"]] if free < baseline else []
        result.append(dict(cap=capacity, rate=rate, baseline=baseline, free=free, budgets=budgets))
    return dict(keys=record["keys"], family=record["family"], cases=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    costs = json.loads(protocol)
    release_spec = json.loads(frozen(costs, "release_protocol"))
    archived = records(frozen(costs, "release_evidence"))
    assert archived["protocol_sha256"] == costs["release_protocol_sha256"]
    parent = json.loads(frozen(release_spec, "cohort_protocol"))
    frozen(parent, "tile_protocol")
    grid = records(frozen(parent, "tile_evidence"))
    spec = dict(costs, rates=parent["rates"])
    result = [matched_cases(group, old, spec, release_spec)
              for group, old in zip(cohorts(grid["cases"], parent["cohort_size"]), archived["cohorts"], strict=True)]
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cohorts=result)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode()+b"\n", mtime=0))
    print("Computed convolution buffer-control price boundaries on", len(result), "cohorts", flush=True)


if __name__ == "__main__":
    main()
