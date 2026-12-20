"""Optimize certified convolution modes under different result-memory release units."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from conv_cohort_service import EMPTY, advance, cohorts, prepared_plan
from conv_format_lifetimes import frozen, records


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-result-release-granularity-20261216/protocol.json"


def space_at(releases, capacity, need):
    """First release time leaving a suffix of live records small enough to admit."""
    used = need
    for done, amount in reversed(releases):
        if used + amount > capacity:
            return done
        used += amount
    return 0


def step(state, plan, limits, rate, *, prefetched=None, join_update=False):
    """Use the declared output lifetimes in the existing ordered stage model."""
    inputs, cap, layout = limits
    latency, interval, slots, matrix, prepare, inverse = rate
    mode, durations, deadlines, targets = plan
    wino = mode == "winograd"
    split_direct = not wino and layout in ("direct_site", "both")
    split_wino = wino and layout in ("winograd_phased", "both")
    bank_done, prep_free, q_start, commits, matrix_done, returned, receiver, matrices, results = state
    if prefetched is None:
        bank_done = max(bank_done, matrices[-inputs] if len(matrices) >= inputs else 0) + 16
        acquired = bank_done
    else:
        acquired = prefetched
    if wino:
        prep_free = max(prep_free, acquired) + prepare
    ready = prep_free if wino else acquired
    footprint = 10240 if wino else (512 if split_direct else 2048)
    free = list(results)
    timestamp = max(ready, matrix_done, space_at(free, cap, footprint))
    history = list(commits)
    first, job = None, 0
    gates = {cut+1 for cut in targets[:-1]} if split_direct else set()
    for cut, count in enumerate(durations):
        if cut in gates:
            timestamp = max(timestamp, space_at(free, cap, footprint))
        while job < len(deadlines) and deadlines[job] == cut:
            start = ready if q_start < 0 else max(ready, q_start+interval)
            if len(history) >= slots:
                start = max(start, history[-slots])
            q_start = start
            publish = max(timestamp, q_start+latency, history[-1] if history else 0)
            history.append(publish)
            job += 1
        if history:
            timestamp = max(timestamp, history[-1])
        timestamp += count*matrix
        if cut in targets:
            returned = max(returned, timestamp)+2
            if not wino:
                receiver = max(returned, receiver) + 1
                if join_update:
                    # Serialize the accumulation port with the FP32 return
                    # stream. Read and write each 512-byte join vector at
                    # two slots per transfer, with a vector add between them.
                    receiver += 5
                    returned = receiver
                first = receiver if first is None else first
                if split_direct:
                    free.append((receiver, 512))
    assert job == len(deadlines)
    if wino:
        inverse_done = max(returned, receiver)+inverse
        stride = 6 if join_update else 1
        first, receiver = inverse_done + stride, inverse_done + 4 * stride
        if join_update:
            returned = receiver
        if split_wino:
            free.append((inverse_done, 8192))
            free.extend((inverse_done + i * stride, 512) for i in range(1, 5))
    if not split_direct and not split_wino:
        free.append((receiver, footprint))
    assert first is not None
    next_state = (bank_done, prep_free, q_start, tuple(history[-slots:]), timestamp, returned,
                  receiver, (*matrices, timestamp), tuple(free))
    return next_state, (first, receiver)


def distinct_plans(tile, modes):
    signatures = set()
    for mode in modes:
        plan = prepared_plan(tile, mode)
        signature = (mode == "winograd", *plan[1:])
        if signature not in signatures:
            signatures.add(signature)
            yield plan


def solve(group, limits, rate, choices):
    available = [list(distinct_plans(item, choices)) for item in group]
    best = {}
    leaves = 0

    def visit(index, state, sequence, endpoints):
        nonlocal leaves
        if index == len(group):
            leaves += 1
            family = "winograd" if all(mode == "winograd" for mode in sequence) else (
                "mixed" if "winograd" in sequence else "direct")
            last = endpoints[-1][-1]
            if family not in best or last < best[family]["last"]:
                best[family] = dict(last=last, modes=sequence, times=endpoints)
            return
        for plan in available[index]:
            next_state, output = step(state, plan, limits, rate)
            if limits[2] == "whole":
                assert (next_state, output) == advance(state, plan, (*limits[:2], "compact"), rate)
            visit(index+1, next_state, (*sequence, plan[0]), (*endpoints, output))

    visit(0, EMPTY, (), ())
    return dict(leaves=leaves, best=best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    parent = json.loads(frozen(spec, "cohort_protocol"))
    frozen(parent, "tile_protocol")
    grid = records(frozen(parent, "tile_evidence"))
    assert grid["protocol_sha256"] == parent["tile_protocol_sha256"]
    result = []
    for group in cohorts(grid["cases"], parent["cohort_size"]):
        tested = []
        for cap, rate, layout in product(spec["result_budget_bytes"], parent["rates"], spec["layouts"]):
            limits = spec["input_slots"], cap, layout
            tested.append(dict(limits=limits, rate=rate, result=solve(group, limits, rate, spec["choices"])))
        result.append(dict(keys=[item["key"] for item in group], family=group[0]["family"], tested=tested))
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cohorts=result)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode()+b"\n", mtime=0))
    print("Computed result lifetime service on", len(result), "cohorts", flush=True)


if __name__ == "__main__":
    main()
