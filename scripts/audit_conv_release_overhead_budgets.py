"""Check overhead limits using a numeric dependency graph at each boundary."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile

from audit_conv_cohort_service import frozen_root, rebuild_cohorts, reduced_modes

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-release-overhead-budgets-20261216/protocol.json"
EMPTY = (0, 0, None, (), 0, 0, 0, (), (), (0,))


def graph_tile(prior, mode, plan, refine, cap, input_slots, rate, acquire, notice):
    """Build and evaluate one tile's nodes in topological order."""
    read, prep, q, pending, last_matrix, link, vector, inputs, free_nodes, totals = prior
    latency, interval, credit, matrix, prepare, inverse = rate
    durations = plan["duration"]
    targets = set(plan["targets"])
    conversions = Counter(job[0] for job in plan["jobs"])
    wino = mode == "winograd"
    prefix = list(totals)
    released = list(free_nodes)
    commits = list(pending)
    read = max(read, inputs[-input_slots] if len(inputs) >= input_slots else 0)+16
    if wino:
        prep = max(read, prep)+prepare
    ready = prep if wino else read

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


def witness_time(group, sequence, cap, input_slots, rate, acquire, notice):
    state = EMPTY
    for tile, (mode, refine) in zip(group, sequence, strict=True):
        state = graph_tile(state, mode, tile["plans"][mode], refine, cap, input_slots, rate, acquire, notice)
    return state[6]


def no_improvement(group, modes, cap, slots_in, rate, acquire, notice, deadline, uniform):
    possible = [reduced_modes(tile, modes) for tile in group]

    def visit(depth, state, direct_choice, wino_choice):
        if depth == len(group):
            return False
        tile = group[depth]
        for mode, refine in product(possible[depth], (False, True)):
            wino = mode == "winograd"
            chosen = wino_choice if wino else direct_choice
            if uniform and chosen is not None and chosen != refine:
                continue
            updated = graph_tile(state, mode, tile["plans"][mode], refine, cap, slots_in, rate, acquire, notice)
            if updated[6] > deadline:
                continue
            if not visit(depth+1, updated, direct_choice if wino else refine, refine if wino else wino_choice):
                return False
        return True

    return visit(0, EMPTY, None, None)


def old_records(costs):
    raw = (ROOT / costs["release_protocol"]).read_bytes()
    assert sha256(raw).hexdigest() == costs["release_protocol_sha256"]
    release_spec = json.loads(raw)
    evidence = ROOT / costs["release_evidence"]
    assert sha256(evidence.read_bytes()).hexdigest() == costs["release_evidence_sha256"]
    with zipfile.ZipFile(evidence) as archive:
        old = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    assert old["protocol_sha256"] == costs["release_protocol_sha256"]
    predecessor = (ROOT / release_spec["cohort_protocol"]).read_bytes()
    assert sha256(predecessor).hexdigest() == release_spec["cohort_protocol_sha256"]
    return release_spec, old, json.loads(predecessor)


def check_limit(group, best, cap, release_spec, rate, acquire, deadline, uniform):
    limit = best["limit"]
    if limit < 0:
        assert limit == -1 and best["sequence"] == [] and best["envelope"] == []
        return
    modes = release_spec["choices"]
    assert len(best["sequence"]) == len(group)
    assert all(mode in modes and isinstance(refine, bool) for mode, refine in best["sequence"])
    if uniform:
        for wino in (False, True):
            assert len({refine for mode, refine in best["sequence"] if (mode == "winograd") == wino}) <= 1

    def envelope_at(price):
        return max(slope*price+value for slope, value in enumerate(best["envelope"]) if value is not None)

    assert envelope_at(limit) == witness_time(group, best["sequence"], cap, release_spec["input_slots"],
                                               rate, acquire, limit) <= deadline
    assert envelope_at(limit+1) == witness_time(group, best["sequence"], cap, release_spec["input_slots"],
                                                 rate, acquire, limit+1) > deadline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    release_spec, old, parent = old_records(spec)
    groups = rebuild_cohorts(frozen_root(parent), parent["cohort_size"])
    totals = defaultdict(Counter)
    witnesses = {}
    counts = Counter()
    grid = list(product(release_spec["result_budget_bytes"], parent["rates"]))
    for record, prior, group in zip(report["cohorts"], old["cohorts"], groups, strict=True):
        assert record["keys"] == prior["keys"] == [row["key"] for row in group]
        assert record["family"] == prior["family"] == group[0]["family"]
        old_grid = {(r["limits"][1], tuple(r["rate"]), r["limits"][2]): r["result"]["best"] for r in prior["tested"]}
        for case, (cap, rate) in zip(record["cases"], grid, strict=True):
            assert (case["cap"], case["rate"]) == (cap, rate)
            before = min(r["last"] for r in old_grid[cap, tuple(rate), "whole"].values())
            free = min(r["last"] for r in old_grid[cap, tuple(rate), "both"].values())
            assert (case["baseline"], case["free"]) == (before, free)
            counts["cases"] += 1
            if free == before:
                assert not case["budgets"]
                counts["closed_at_zero"] += 1
                continue
            assert free < before
            counts["open_at_zero"] += 1
            preceding = {"uniform": None, "selective": None}
            for acquire, budget in zip(spec["acquire_prices"], case["budgets"], strict=True):
                counts["budget_settings"] += 1
                limits = {name: result["limit"] for name, result in budget["best"].items()}
                assert set(limits) == set(preceding)
                assert limits["selective"] >= limits["uniform"]
                stats = totals[str(acquire)]
                for name, limit in limits.items():
                    assert preceding[name] is None or limit <= preceding[name]
                    preceding[name] = limit
                    stats[f"{name}_open"] += limit >= 0
                    stats[f"{name}_one_release_slot"] += limit >= 1
                    stats[f"{name}_two_release_slots"] += limit >= 2
                    stats[f"{name}_four_release_slots"] += limit >= 4
                    check_limit(group, budget["best"][name], cap, release_spec, rate, acquire, before-1,
                                name == "uniform")
                    if name == "uniform" and limit == limits["selective"]:
                        continue
                    assert no_improvement(group, release_spec["choices"], cap, release_spec["input_slots"],
                                          rate, acquire, limit+1, before-1, name == "uniform")
                gap = limits["selective"]-limits["uniform"]
                stats["strict_selective"] += gap > 0
                candidate = dict(keys=record["keys"], family=record["family"], cap=cap, rate=rate,
                                 acquire=acquire, baseline=before, free=free, limits=limits,
                                 sequence=budget["best"]["selective"]["sequence"])
                for key, value in (("selective_advantage", gap), ("largest_notice", limits["selective"])):
                    if value > witnesses.get(key, {"difference": 0})["difference"]:
                        witnesses[key] = dict(candidate, difference=value)
    result = dict(counts=dict(counts), totals={key: dict(value) for key, value in totals.items()},
                  witnesses=witnesses, cohorts=len(groups))
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
