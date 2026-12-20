"""Find whether early weight loading can retain the separated-bank SANA dates."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
import heapq
import json
from pathlib import Path

from check_sana_posted_operand_writes import ARCHIVE, restore
from residual_layer_placement import BANK_WORD, RHS_BLOCK
from sana_qkv_feeder_banks import INPUT, NATIVE, TIMED, TILE, Shape, phased_tail


@dataclass(frozen=True)
class Load:
    job: int
    address: int
    release: int
    due: int
    immediate_predecessor_due: int
    ticks: int


def inventory(cal, route):
    spans = {job: (start, end) for start, end, job, _ in cal.trace}
    qkv_start = min(spans[cal.weights[0]][0], *(spans[job][0] for job in cal.tile_loads[0]["writes"]))
    if route == "storage":
        assert qkv_start >= 0
    readers = defaultdict(list)
    for consumer, producer in cal.operand_reads.items():
        readers[producer].append(spans[consumer])
    loads = []
    previous_at = {}
    for job in cal.weights:
        start, end = spans[job]
        address, size, mode, _ = cal.accesses[job]
        assert mode == "write" and size == RHS_BLOCK
        readers_here = readers[job]
        due = min(start for start, _ in readers_here)
        release = previous_at.get(address, qkv_start)
        assert release <= start < end <= due
        previous_at[address] = max(end for _, end in readers_here)
        loads.append(Load(job, address, release, due, start, size // BANK_WORD))
    return qkv_start, loads, spans


def free_service(cal, weight_ids, start, stop, spans, *, shared):
    """Union of fixed bank or DMA exclusions for a full-width RHS stripe."""
    blocked = []
    for job, (lane, _, _, _) in enumerate(cal.tasks):
        if job in weight_ids:
            continue
        if lane == "dma":
            blocked.append(cal.timeline[job])
        elif shared and job in spans:
            # One access to any of the eight banks prevents a full RHS beat.
            blocked.append(spans[job])
    gaps = []
    cursor = start
    for left, right in sorted(blocked):
        if right <= cursor or left >= stop:
            continue
        if cursor < left:
            gaps.append((cursor, left))
        cursor = min(stop, max(right, cursor))
    if cursor < stop:
        gaps.append((cursor, stop))
    return gaps


def fixed_commands(loads, gaps):
    """Earliest placement of whole blocks in the original DMA order."""
    cursor = 0
    stream = iter(gaps)
    window = next(stream, None)
    for load in loads:
        while window:
            left, right = window
            start = max(left, load.release, cursor)
            if start + load.ticks <= right:
                break
            window = next(stream, None)
        if window is None or start + load.ticks > load.due:
            return dict(feasible=False, witness=load.job, due=load.due)
        cursor = start + load.ticks
    return dict(feasible=True, final_write=cursor)


def preemptible(loads, gaps, startup=None):
    """EDF across all available ticks, with free beat-level switching."""
    options = sorted((load.release if startup is None else startup, load.due, load.job, load.ticks)
                     for load in loads)
    pending = []
    done = 0
    next_load = 0
    final = 0
    for left, right in gaps:
        tick = left
        while tick < right:
            while next_load < len(options) and options[next_load][0] <= tick:
                _, due, job, work = options[next_load]
                heapq.heappush(pending, (due, job, work))
                next_load += 1
            if not pending:
                if next_load == len(options):
                    break
                tick = min(right, options[next_load][0])
                continue
            due, job, work = heapq.heappop(pending)
            if tick >= due:
                return dict(feasible=False, witness=job, due=due, unissued_ticks=work, completed=done)
            next_release = options[next_load][0] if next_load < len(options) else right
            duration = min(work, right - tick, next_release - tick, due - tick)
            assert duration > 0
            tick += duration
            final = tick
            if duration == work:
                done += 1
            else:
                heapq.heappush(pending, (due, job, work - duration))
    if done == len(loads):
        return dict(feasible=True, final_write=final, completed=done)
    due, job, work = min([*pending, *((d, j, w) for _, d, j, w in options[next_load:])])
    return dict(feasible=False, witness=job, due=due, unissued_ticks=work, completed=done)


def audit(cal, route, topology):
    start, loads, spans = inventory(cal, route)
    stop = max(load.due for load in loads)
    free = free_service(cal, set(cal.weights), start, stop, spans, shared=topology == "unified")
    if topology == "separate_rhs":
        for loan in loads:
            actual_start, actual_end = spans[loan.job]
            assert actual_end - actual_start == loan.ticks
            assert loan.release <= actual_start < actual_end <= loan.due
    cases = {}
    for shared in (False, True):
        available = free_service(cal, set(cal.weights), start, stop, spans, shared=shared)
        full = fixed_commands(loads, available)
        released = preemptible(loads, available)
        no_retain = preemptible(loads, available, startup=start)
        assert not full["feasible"] or released["feasible"]
        assert not released["feasible"] or no_retain["feasible"]
        cases["merged" if shared else "independent"] = dict(
            fixed_order=full, preemptible=released, all_addresses_free=no_retain,
            total_available_ticks=sum(b - a for a, b in available),
            longest_window=max((b - a for a, b in available), default=0),
        )
    assert cases["independent"]["fixed_order"]["feasible"]
    if topology == "unified":
        assert cases["merged"]["fixed_order"]["feasible"]
    return dict(qkv_start=start, final_weight_due=stop, loads=len(loads),
                reused_slots=len(loads) - len({load.address for load in loads}),
                weight_ticks=sum(x.ticks for x in loads),
                moved_release=sum(load.release < load.immediate_predecessor_due for load in loads),
                **cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archive = ARCHIVE.read_bytes()
    native, source, timed = (json.loads(p.read_bytes()) for p in (NATIVE, INPUT, TIMED))
    shape = Shape(**next(r["shape"] for r in source["results"]["sana"]
                         if r["core_vectors"] == TILE and r["dma_profile"] == "rolling_lhs"))
    plans = {p["order"]: p for p in timed["plans"]}
    results = []
    for record in json.loads(gzip.decompress(archive)):
        ports, topology = record["ports"], record["topology"]
        if ports != "wide":
            continue
        profile = next(r for r in timed["results"] if r["ports"] == ports)
        tail = phased_tail(shape, native["geometry"], profile)
        checks = {r["order"]: r for r in profile["comparison"]}
        for case in record["results"]:
            fixed = case["static"]
            cal = restore(shape, fixed, profile, tail, plans, checks, case["cap"], "storage", topology)
            results.append(dict(topology=topology, cap=case["cap"], export=fixed["export"],
                                **audit(cal, "storage", topology)))
    args.output.write_text(json.dumps(dict(archive_sha256=sha256(archive).hexdigest(),
                                           cases=results), sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
