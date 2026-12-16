"""Price a deferred mode gate with live source and result state across cohorts."""

import argparse
from bisect import bisect_left
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from conv_cohort_service import cohorts
from conv_format_lifetimes import frozen, records
from conv_lifetime_information_budget import read_inputs


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-overlapped-observation-20261216/protocol.json"
EMPTY = (0, 0, None, (), 0, 0, 0, (), (), (0,))
POLICIES = ("static", "upfront", "receiver_wait", "receiver_prefetch", "matrix_prefetch")


def tile_step(state, plan, mode, refine, cap, read_slots, rate, scenario, observe=0):
    read, prep, q, pending, last_matrix, link, vector, inputs, free_nodes, totals = state
    latency, interval, credit, matrix, prepare, inverse = rate
    acquire, notice = scenario
    durations = plan["duration"]
    targets = set(plan["targets"])
    conversions = Counter(job[0] for job in plan["jobs"])
    wino = mode == "winograd"
    prefix, released, commits = list(totals), list(free_nodes), list(pending)
    read = max(read, inputs[-read_slots] if len(inputs) >= read_slots else 0)+16
    ready = max(read, observe)
    if wino:
        prep = max(ready, prep)+prepare
        ready = prep

    def publish(clock, size):
        released.append(clock)
        prefix.append(prefix[-1]+size)

    footprint = 10240 if wino else (512 if refine else 2048)
    for cut, duration in enumerate(durations):
        gate = max(ready, last_matrix)
        if cut == 0 or (refine and not wino and cut-1 in targets):
            expired = bisect_left(prefix, prefix[-1]+footprint-cap)
            assert expired < len(prefix)
            if expired:
                gate = max(gate, released[expired-1])
            if cut:
                gate += acquire
        for _ in range(conversions[cut]):
            q = max(ready, q+interval if q is not None else ready,
                    commits[-credit] if len(commits) >= credit else 0)
            commits.append(max(q+latency, gate, commits[-1] if commits else 0))
        last_matrix = max(gate, commits[-1] if commits else 0)+duration*matrix
        if cut in targets:
            link = max(last_matrix, link)+2
            if not wino:
                vector = max(link, vector)+1
                if refine:
                    if cut != len(durations)-1:
                        vector += notice
                    publish(vector, 512)
    if wino:
        vector = max(link, vector)+inverse
        if refine:
            vector += notice
            publish(vector, 8192)
        for site in range(4):
            vector += 1
            if refine:
                if site < 3:
                    vector += notice
                publish(vector, 512)
    if not refine:
        publish(vector, footprint)
    return (read, prep, q, tuple(commits[-credit:]), last_matrix, link, vector,
            (*inputs, last_matrix), tuple(released), tuple(prefix))


def replay(group, sequence, state, spec, scenario, observe=0):
    for tile, (mode, refine) in zip(group, sequence, strict=True):
        state = tile_step(state, tile["plans"][mode], mode, refine, spec["capacity"],
                          spec["input_slots"], spec["rate"], scenario, observe)
    return state


def schedule_menu(record, coarse):
    menu = {tuple((mode, False) for mode in row["modes"]) for row in coarse.values()}
    for key in ("static", "one_bit", "paid_bit"):
        item = record["result"][key]
        if item:
            menu.update(tuple(map(tuple, plan["sequence"])) for plan in item["library"])
    for plan in record["result"]["menu_sizes"][0]["library"]:
        menu.add(tuple(map(tuple, plan["sequence"])))
    return sorted(menu)


def start_bound(policy, state, query):
    if policy == "static":
        return state, 0
    if policy == "receiver_wait":
        return (max(state[0], state[6]+query), *state[1:]), 0
    finish = state[4] if policy == "matrix_prefetch" else state[6]
    return state, finish+query


def options(first, second, spec, scenarios, policy):
    result = []
    query = spec["query_cost"]
    offset = query if policy == "upfront" else 0
    for i, first_menu in enumerate(first["menu"]):
        row = []
        states = first["states"][i]
        outputs = tuple(state[6]+offset for state in states)
        for j, second_menu in enumerate(second["menu"]):
            clocks = []
            for state, scenario in zip(states, scenarios, strict=True):
                prior, gate = start_bound("static" if policy == "upfront" else policy, state, query)
                clocks.append(replay(second["tiles"], second_menu, prior, spec, scenario, gate)[6]+offset)
            row.append(dict(first=i, second=j, first_times=outputs, last_times=tuple(clocks)))
        result.append(row)
    return result


def choose(table, groups, first_deadline, final_deadline, optimum, shared_first):
    def eligible(item, cell):
        return all(item["first_times"][i] <= first_deadline and item["last_times"][i] <= final_deadline for i in cell)

    def loss(item, cell):
        return max(item["last_times"][i]-optimum[i] for i in cell)

    best = None
    alternatives = table if shared_first else [[item for row in table for item in row]]
    for entries in alternatives:
        selected = []
        for cell in groups:
            possible = [item for item in entries if eligible(item, cell)]
            if not possible:
                break
            selected.append(min(possible, key=lambda item: loss(item, cell)))
        if len(selected) != len(groups):
            continue
        regret = max(loss(item, cell) for item, cell in zip(selected, groups, strict=True))
        if best is None or regret < best["regret"]:
            best = dict(regret=regret, menu=selected)
    return best


def compare(first, second, spec, scenarios):
    direct = options(first, second, spec, scenarios, "static")
    first_deadline = min(states[0][6] for plan, states in zip(first["menu"], first["states"], strict=True)
                         if not any(refine for _, refine in plan))
    coarse = [item["last_times"][0] for row in direct for item in row
              if not any(refine for _, refine in first["menu"][item["first"]])
              and not any(refine for _, refine in second["menu"][item["second"]])
              and item["first_times"][0] <= first_deadline]
    final_deadline = min(coarse)
    optimum = [min(item["last_times"][i] for row in direct for item in row
                   if item["first_times"][i] <= first_deadline) for i in range(len(scenarios))]
    partition = [tuple(i for i, (_, notice) in enumerate(scenarios) if (notice > 0) == value)
                 for value in (False, True)]
    all_regimes = [tuple(range(len(scenarios)))]
    result = {}
    for policy in POLICIES:
        table = direct if policy == "static" else options(first, second, spec, scenarios, policy)
        result[policy] = choose(table, all_regimes if policy == "static" else partition, first_deadline,
                                final_deadline, optimum, policy not in ("static", "upfront"))
    return dict(first_deadline=first_deadline, final_deadline=final_deadline, optimum=optimum, result=result)


def inputs(spec):
    scope = json.loads(frozen(spec, "scope_protocol"))
    information = json.loads(frozen(scope, "information_protocol"))
    pricing = json.loads(frozen(information, "overhead_protocol"))
    release = json.loads(frozen(pricing, "release_protocol"))
    parent = json.loads(frozen(release, "cohort_protocol"))
    grid = records(frozen(parent, "tile_evidence"))
    info_records = records(frozen(scope, "information_evidence"))
    lifetime_records = records(frozen(pricing, "release_evidence"))
    groups = cohorts(grid["cases"], parent["cohort_size"])
    result = []
    scenarios = information["scenarios"]
    settings = dict(spec, input_slots=release["input_slots"])
    for group, info, old in zip(groups, info_records["cohorts"], lifetime_records["cohorts"], strict=True):
        keys = [tile["key"] for tile in group]
        assert keys == info["keys"] == old["keys"]
        item = next(case for case in info["cases"] if (case["cap"], case["rate"]) == (spec["capacity"], spec["rate"]))
        baseline = next(case for case in old["tested"] if case["limits"][1:] == [spec["capacity"], "whole"]
                        and case["rate"] == spec["rate"])
        menu = schedule_menu(item, baseline["result"]["best"])
        states = [[replay(group, sequence, EMPTY, settings, scenario) for scenario in scenarios] for sequence in menu]
        marker = group[0]["key"][0].split("/", 1)[0].split("-", 1)[0]
        result.append(dict(tiles=group, menu=menu, states=states, keys=keys, family=old["family"],
                           workload=(marker, old["family"])))
    return settings, scenarios, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    settings, scenarios, groups = inputs(json.loads(protocol))
    comparisons = []
    for i, j in product(range(len(groups)), repeat=2):
        a, b = groups[i], groups[j]
        if a["workload"] == b["workload"]:
            comparisons.append(dict(first=i, second=j, **compare(a, b, settings, scenarios)))
    summary = dict(protocol_sha256=sha256(protocol).hexdigest(),
                   groups=[{key: group[key] for key in ("keys", "family", "menu")} for group in groups],
                   sessions=comparisons)
    args.output.mkdir(exist_ok=False, parents=True)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(summary, separators=(",", ":")).encode()+b"\n", mtime=0))
    print("Computed observation gates for", len(comparisons), "overlapping sessions", flush=True)


if __name__ == "__main__":
    main()
