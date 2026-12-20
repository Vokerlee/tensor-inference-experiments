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
from sana_qkv_feeder_banks import BANKS, INPUT, NATIVE, TIMED, TILE, Shape, phased_tail


@dataclass(frozen=True)
class Load:
    job: int
    address: int
    release: int
    due: int
    last_read: int
    immediate_predecessor_due: int
    ticks: int
    setup: int


def inventory(cal):
    spans = {job: (start, end) for start, end, job, _ in cal.trace}
    qkv_start = min(spans[cal.weights[0]][0], *(spans[job][0] for job in cal.tile_loads[0]["writes"]))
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
        transfer = size // BANK_WORD
        assert end - start == transfer + 1
        loads.append(Load(job, address, release, due, previous_at[address], start, transfer, 1))
    return qkv_start, loads, spans


def free_service(cal, weight_ids, start, stop, spans, mode):
    """Union of fixed bank or DMA exclusions for a full-width RHS stripe."""
    blocked = []
    masks = {job: mask for _, _, job, mask in cal.trace}
    for job, (lane, _, _, _) in enumerate(cal.tasks):
        if job in weight_ids:
            continue
        if lane == "dma":
            blocked.append(cal.timeline[job])
        elif job in spans:
            # The relaxed merged model ignores partial-bank accesses.
            if (mode == "merged" or mode == "full_bank_only" and masks[job].bit_count() == BANKS
                or mode == "independent" and cal.accesses[job][3]):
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
        service = load.ticks + load.setup
        while window:
            left, right = window
            start = max(left, load.release, cursor)
            if start + service <= right:
                break
            window = next(stream, None)
        if window is None or start + service > load.due:
            return dict(feasible=False, witness=load.job, due=load.due)
        cursor = start + service
    return dict(feasible=True, final_write=cursor)


def preemptible(loads, gaps, startup=None, starts=None):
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
            if starts is not None:
                starts.setdefault(job, tick)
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


def shortage_at(loads, available, due):
    demand = sum(load.ticks for load in loads if load.due <= due)
    service = sum(max(0, min(due, right) - left) for left, right in available)
    return dict(due=due, demand_ticks=demand, service_ticks=service, deficit_ticks=demand - service)


def shortage_after_release(loads, available, due):
    witnesses = []
    for left in {load.release for load in loads if load.due <= due}:
        demand = sum(load.ticks for load in loads if load.release >= left and load.due <= due)
        service = sum(max(0, min(due, b) - max(left, a)) for a, b in available)
        if demand > service:
            witnesses.append(dict(start=left, end=due, demand_ticks=demand,
                                  service_ticks=service, deficit_ticks=demand - service))
    assert witnesses
    return max(witnesses, key=lambda row: row["deficit_ticks"])


def slot_reservation(seeds, rest, starts, boundary):
    ranges = [(boundary, load.last_read) for load in seeds]
    ranges.extend((starts[load.job], load.last_read) for load in rest)
    active = []
    peak = 0
    for start, finish in sorted(ranges):
        while active and active[0] <= start:
            heapq.heappop(active)
        heapq.heappush(active, finish)
        peak = max(peak, len(active))
    return peak * RHS_BLOCK


def upstream_seeds(loads, available, boundary):
    # Only the first instance at each physical address can survive into QKV.
    seen = set()
    for i, load in enumerate(loads):
        if load.address in seen:
            break
        seen.add(load.address)
        tail = loads[i + 1:]
        scheduled = preemptible(tail, available)
        if scheduled["feasible"]:
            whole = fixed_commands(tail, available)
            return dict(feasible=True, seed_blocks=i + 1, bytes=(i + 1) * RHS_BLOCK,
                        fixed_order_after_seed=whole["feasible"], remaining=scheduled)
    failure = shortage_after_release(tail, available, scheduled["due"])
    starts = {}
    relocated = preemptible(tail, available, startup=boundary, starts=starts)
    if relocated["feasible"]:
        relocated["reserved_rhs_bytes"] = slot_reservation(loads[:i], tail, starts, boundary)
    else:
        relocated["shortfall"] = shortage_at(tail, available, relocated["due"])
    return dict(feasible=False, tested_max=i, first_reuse_shortfall=failure,
                relocated_after_seeds=relocated)


def audit(cal, topology):
    start, loads, spans = inventory(cal)
    stop = max(load.due for load in loads)
    cases = {}
    for mode in ("independent", "merged", "full_bank_only"):
        available = free_service(cal, set(cal.weights), start, stop, spans, mode)
        full = fixed_commands(loads, available)
        released = preemptible(loads, available)
        no_retain = preemptible(loads, available, startup=start)
        assert not full["feasible"] or released["feasible"]
        assert not released["feasible"] or no_retain["feasible"]
        cases[mode] = dict(fixed_order=full, preemptible=released, all_addresses_free=no_retain,
                           total_available_ticks=sum(b - a for a, b in available),
                           longest_window=max((b - a for a, b in available), default=0))
        if not no_retain["feasible"]:
            witness = shortage_at(loads, available, no_retain["due"])
            assert witness["deficit_ticks"] > 0
            cases[mode]["first_window_shortfall"] = witness
            cases[mode]["upstream_seed_control"] = upstream_seeds(loads, available, start)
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
                                **audit(cal, topology)))
    args.output.write_text(json.dumps(dict(archive_sha256=sha256(archive).hexdigest(),
                                           cases=results), sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
