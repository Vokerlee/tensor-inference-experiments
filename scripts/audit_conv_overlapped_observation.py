"""Check delayed decisions using source-gate equivalence and exhaustive menu timing."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile

from audit_conv_cohort_service import frozen_root, rebuild_cohorts
from audit_conv_release_overhead_budgets import EMPTY, graph_tile, old_records

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-overlapped-observation-20261216/protocol.json"
POLICIES = ("static", "upfront", "receiver_wait", "receiver_prefetch", "matrix_prefetch")


def protocol_file(owner, field):
    raw = (ROOT / owner[field]).read_bytes()
    assert sha256(raw).hexdigest() == owner[f"{field}_sha256"]
    return json.loads(raw)


def independent_inputs(spec):
    scope = protocol_file(spec, "scope_protocol")
    info = protocol_file(scope, "information_protocol")
    pricing = protocol_file(info, "overhead_protocol")
    release, coarse, parent = old_records(pricing)
    with zipfile.ZipFile(ROOT / scope["information_evidence"]) as box:
        assert sha256((ROOT / scope["information_evidence"]).read_bytes()).hexdigest() == scope["information_evidence_sha256"]
        prior = json.loads(gzip.decompress(box.read("summary.json.gz")))
    assert prior["protocol_sha256"] == scope["information_protocol_sha256"]
    groups = rebuild_cohorts(frozen_root(parent), parent["cohort_size"])
    result = []
    for group, info_record, coarse_record in zip(groups, prior["cohorts"], coarse["cohorts"], strict=True):
        keys = [tile["key"] for tile in group]
        assert keys == info_record["keys"] == coarse_record["keys"]
        case = next(row for row in info_record["cases"] if (row["cap"], row["rate"]) == (spec["capacity"], spec["rate"]))
        before = next(row for row in coarse_record["tested"] if row["limits"][1:] == [spec["capacity"], "whole"]
                      and row["rate"] == spec["rate"])
        sequences = [tuple((mode, False) for mode in row["modes"]) for row in before["result"]["best"].values()]
        for role, record in case["result"].items():
            if role in ("static", "one_bit", "paid_bit") and record:
                sequences.extend(tuple(map(tuple, plan["sequence"])) for plan in record["library"])
            if role == "menu_sizes":
                sequences.extend(tuple(map(tuple, plan["sequence"])) for plan in record[0]["library"])
        menu = sorted(set(sequences))
        tag = group[0]["key"][0].split("/", 1)[0].split("-", 1)[0]
        result.append(dict(group=group, menu=menu, keys=keys, family=coarse_record["family"],
                           workload=(tag, coarse_record["family"])))
    return result, info["scenarios"], release["input_slots"]


def run_scalar(group, plan, entry, spec, scenario, slots, gate=0):
    """The dependent chain sees a virtual raw completion; update the real raw clock separately."""
    state = entry
    acquire, notice = scenario
    for tile, (mode, refine) in zip(group, plan, strict=True):
        raw = max(state[0], state[7][-slots] if len(state[7]) >= slots else 0)+16
        translated = (max(state[0], gate-16), *state[1:])
        timed = graph_tile(translated, mode, tile["plans"][mode], refine,
                           spec["capacity"], slots, spec["rate"], acquire, notice)
        assert timed[0] == max(raw, gate)
        state = (raw, *timed[1:])
    return state


def timing(first, second, i, j, spec, scenarios, slots, policy):
    first_times, last_times = [], []
    query = spec["query_cost"]
    offset = query if policy == "upfront" else 0
    for state, scenario in zip(first["states"][i], scenarios, strict=True):
        first_times.append(state[6]+offset)
        gate = 0
        if policy == "receiver_wait":
            state = (max(state[0], state[6]+query), *state[1:])
        elif policy == "receiver_prefetch":
            gate = state[6]+query
        elif policy == "matrix_prefetch":
            gate = state[4]+query
        result = run_scalar(second["group"], second["menu"][j], state, spec, scenario, slots, gate)
        last_times.append(result[6]+offset)
    return first_times, last_times


def earliest_cell(value_grid, cell, deadline, optimum, initial=None):
    labels = ((key, pair) for key, pair in value_grid.items() if initial is None or key[0] == initial)
    return min((max(b[s]-optimum[s] for s in cell) for _, (a, b) in labels
                if all(a[s] <= deadline[0] and b[s] <= deadline[1] for s in cell)), default=None)


def optimum_policy(value_grid, partition, deadline, optimum, first_count, shared):
    choices = range(first_count) if shared else (None,)
    values = []
    for i in choices:
        cells = [earliest_cell(value_grid, cell, deadline, optimum, i) for cell in partition]
        if all(value is not None for value in cells):
            values.append(max(cells))
    return min(values, default=None)


def verify_result(record, values, optimum, deadline, partition, shared, first_count):
    best = optimum_policy(values, partition, deadline, optimum, first_count, shared)
    if record is None:
        assert best is None
        return None
    assert len(record["menu"]) == len(partition)
    first = set()
    verified = []
    for branch, cell in zip(record["menu"], partition, strict=True):
        key = branch["first"], branch["second"]
        first.add(key[0])
        times = values[key]
        assert times == (branch["first_times"], branch["last_times"])
        assert all(times[0][i] <= deadline[0] and times[1][i] <= deadline[1] for i in cell)
        verified.extend(times[1][i]-optimum[i] for i in cell)
    assert not shared or len(first) == 1
    assert max(verified) == best == record["regret"]
    return best


def check_session(first, second, record, spec, scenarios, slots):
    indices = list(product(range(len(first["menu"])), range(len(second["menu"]))))
    direct = {key: timing(first, second, *key, spec, scenarios, slots, "static") for key in indices}
    coarse_first = {i for i, sequence in enumerate(first["menu"]) if not any(flag for _, flag in sequence)}
    coarse_second = {j for j, sequence in enumerate(second["menu"]) if not any(flag for _, flag in sequence)}
    first_deadline = min(first["states"][i][0][6] for i in coarse_first)
    final_deadline = min(b[0] for (i, j), (a, b) in direct.items()
                         if i in coarse_first and j in coarse_second and a[0] <= first_deadline)
    optimum = [min(b[s] for a, b in direct.values() if a[s] <= first_deadline) for s in range(len(scenarios))]
    assert (record["first_deadline"], record["final_deadline"], record["optimum"]) == (
        first_deadline, final_deadline, optimum)
    partition = [[i for i, (_, notice) in enumerate(scenarios) if (notice > 0) == value] for value in (False, True)]
    deadline = first_deadline, final_deadline
    summaries, grid = {}, {}
    for policy in POLICIES:
        values = direct if policy == "static" else {
            key: timing(first, second, *key, spec, scenarios, slots, policy) for key in indices}
        grid[policy] = values
        summaries[policy] = verify_result(record["result"][policy], values, optimum, deadline,
                                         [range(len(scenarios))] if policy == "static" else partition,
                                         policy not in ("static", "upfront"), len(first["menu"]))
    for key in indices:
        i, j = key
        for index, scenario in enumerate(scenarios):
            solo = run_scalar(second["group"], second["menu"][j], EMPTY, spec, scenario, slots)[6]
            assert grid["receiver_wait"][key][1][index] == first["states"][i][index][6]+spec["query_cost"]+solo
            assert grid["matrix_prefetch"][key][1][index] <= grid["receiver_prefetch"][key][1][index]
            assert grid["receiver_prefetch"][key][1][index] <= grid["receiver_wait"][key][1][index]
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    groups, scenarios, slots = independent_inputs(spec)
    for group, observed in zip(groups, report["groups"], strict=True):
        assert observed["keys"] == group["keys"] and observed["family"] == group["family"]
        assert observed["menu"] == [[list(step) for step in seq] for seq in group["menu"]]
        group["states"] = [[run_scalar(group["group"], menu, EMPTY, spec, s, slots) for s in scenarios]
                           for menu in group["menu"]]
    expected = {(i, j) for i, a in enumerate(groups) for j, b in enumerate(groups) if a["workload"] == b["workload"]}
    checked = set()
    counts = {"repeat": Counter(), "distinct": Counter()}
    witnesses = {}
    for session in report["sessions"]:
        i, j = session["first"], session["second"]
        assert (i, j) in expected and (i, j) not in checked
        checked.add((i, j))
        result = check_session(groups[i], groups[j], session, spec, scenarios, slots)
        stats = counts["repeat" if i == j else "distinct"]
        stats["sessions"] += 1
        for policy, value in result.items():
            if policy == "static":
                continue
            stats[f"{policy}_safe"] += value is not None
            stats[f"{policy}_improves"] += value is not None and value < result["static"]
        for early, later in (("receiver_prefetch", "receiver_wait"), ("matrix_prefetch", "receiver_prefetch"),
                             ("matrix_prefetch", "upfront")):
            key = f"{early}_vs_{later}"
            a, b = result[early], result[later]
            stats[f"{key}_rescues"] += a is not None and b is None
            if a is not None and b is not None:
                difference = b-a
                stats[f"{key}_improves"] += difference > 0
                if difference > witnesses.get(key, {"difference": 0})["difference"]:
                    witnesses[key] = dict(difference=difference, first=i, second=j, outcomes=result,
                                          first_deadline=session["first_deadline"],
                                          final_deadline=session["final_deadline"], optimum=session["optimum"])
            if a is not None and b is None and key not in witnesses:
                witnesses[key] = dict(difference=0, first=i, second=j, outcomes=result,
                                      first_deadline=session["first_deadline"],
                                      final_deadline=session["final_deadline"], optimum=session["optimum"])
    assert checked == expected
    audit = dict(settings=len(checked), cohorts=len(groups), counts={key: dict(value) for key, value in counts.items()},
                 witnesses=witnesses)
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
