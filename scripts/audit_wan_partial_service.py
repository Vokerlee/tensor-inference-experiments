"""Replay finite scaled-partial service on archived Wan convolution work."""

import argparse
from collections import Counter, OrderedDict, defaultdict, deque
from heapq import heappop, heappush
from itertools import product
import json
from pathlib import Path
from typing import NamedTuple

from audit_learned_wan_rhs_scales import PANEL, PROTOCOL, TAPS, load, prepared_sources, source_tiles
from audit_wan_segmented_accumulation import GROUP, chunks, quantized
from lowbit_convolution_vector_contract import AT


RHS_BYTES = 256 * PANEL + PANEL  # Prepared codes and one-byte output exponents.
VECTOR_BYTES = 4 * PANEL
DOT_LATENCY = 2
UPDATE_TICKS = 1


class Job(NamedTuple):
    preparation: int
    new_contraction: bool
    sideband_delay: int
    destinations: tuple


def get_work(tiles, route, order, cache_size, late, visits=None):
    prepared = [prepared_sources(quantized(tile)[0]) for tile in tiles]
    if visits is None:
        if order == "tile-major":
            visits = product(range(len(tiles)), range(2))
        else:
            visits = ((tile, panel) for panel, tile in product(range(2), range(len(tiles))))
    resident = OrderedDict()
    work = []
    demand = Counter()
    for tile, panel in visits:
        direct, transformed = prepared[tile]
        for tap in range(TAPS):
            if route == "im2col":
                blocks = ((dt, direct[tap][dt + time], (time,)) for dt, time in product(range(3), range(2)))
            else:
                blocks = ((plane, transformed[tap][plane], tuple(t for t in range(2) if AT[t][plane]))
                          for plane in range(4))
            for position, row, destinations in blocks:
                key = (panel, tap, position)
                miss = key not in resident
                if miss:
                    resident[key] = None
                    if len(resident) > cache_size:
                        resident.popitem(last=False)
                    demand["rhs_bytes"] += RHS_BYTES
                else:
                    resident.move_to_end(key)
                groups = chunks(row, GROUP)
                narrow = [max(map(abs, block)) <= 7 for block in groups]
                payload = sum(GROUP // 2 if small else GROUP for small in narrow)
                demand["lhs_bytes"] += payload
                demand["narrow_groups"] += sum(narrow)
                demand["rhs_misses"] += miss
                demand["contractions"] += 1
                # One prepared contraction at a time. Loads serialize with
                # preparation, and the single reduction pipeline is separate.
                preparation = (RHS_BYTES + 4095) // 4096 * int(miss) + (payload + 127) // 128
                targets = tuple((tile, panel, t) for t in destinations)
                for group in range(len(groups)):
                    # The group scale exists at the feeder. This compares a
                    # delayed first delivery on a miss to eager forwarding.
                    delay = late if miss and group == 0 else 0
                    work.append(Job(preparation if group == 0 else 0, group == 0, delay, targets))
    return tuple(work), dict(demand)


def service_ticks(job, fanout):
    return ((len(job.destinations) + fanout - 1) // fanout) * UPDATE_TICKS


def peak_overlap(events):
    current = peak = 0
    for boundary in sorted(events):
        current += events[boundary]
        assert current >= 0
        peak = max(peak, current)
    assert current == 0
    return peak


def credit_lower_bounds(jobs, entries, fanout):
    """Necessary credits for the fixed, unstalled issue calendar."""
    release_events = defaultdict(int)
    work = bottleneck = 0
    best_cut = entries[0]
    max_cost = max(service_ticks(job, fanout) for job in jobs)
    block_start = entries[0]
    for job, time in zip(jobs, entries, strict=True):
        best_cut = max(best_cut, time - work)
        work += service_ticks(job, fanout)
        bottleneck = max(bottleneck, work - time + best_cut)
        if job.new_contraction:
            block_start = time
        release_events[time] += 1
        release_events[max(time + DOT_LATENCY, block_start + job.sideband_delay) + 1] -= 1
    return (bottleneck + max_cost - 1) // max_cost, peak_overlap(release_events)


def closed_fifo(jobs, depth, fanout):
    entries, alignments, completions = [], [], []
    previous_issue = -1
    available_align = available_update = 0
    contraction_start = 0
    for i, job in enumerate(jobs):
        ready = previous_issue + 1 + job.preparation
        if job.new_contraction:
            contraction_start = ready
        header = contraction_start + job.sideband_delay
        if i >= depth:
            ready = max(ready, completions[i - depth])
        entries.append(ready)
        available_align = max(ready + DOT_LATENCY, header, available_align) + 1
        alignments.append(available_align)
        available_update = max(available_align, available_update) + service_ticks(job, fanout)
        completions.append(available_update)
        previous_issue = ready
    return entries, alignments, completions


def local_service(jobs, depth, fanout, reorder):
    """Keep credits until all destination updates have committed."""
    issue = [None] * len(jobs)
    align = [None] * len(jobs)
    finish = [None] * len(jobs)
    updates = deque()
    waiting = [] if reorder else deque()
    ready = []
    align_job = update_job = None
    align_end = update_end = 0
    live = next_issue = completed = peak = tick = 0
    earliest = jobs[0].preparation
    contraction_start = earliest
    accumulation_starts = {}
    accumulation_ends = {}

    while completed < len(jobs):
        if update_job is not None and tick == update_end:
            finish[update_job] = tick
            for target in jobs[update_job].destinations:
                accumulation_ends[target] = tick
            update_job = None
            completed += 1
            live -= 1
        if align_job is not None and tick == align_end:
            align[align_job] = tick
            updates.append(align_job)
            align_job = None
        if update_job is None and updates:
            update_job = updates.popleft()
            for target in jobs[update_job].destinations:
                accumulation_starts.setdefault(target, tick)
            update_end = tick + service_ticks(jobs[update_job], fanout)
        if next_issue < len(jobs) and earliest <= tick and live < depth:
            job = jobs[next_issue]
            issue[next_issue] = tick
            release = max(tick + DOT_LATENCY, contraction_start + job.sideband_delay)
            if reorder:
                heappush(waiting, (release, next_issue))
            else:
                waiting.append((release, next_issue))
            next_issue += 1
            live += 1
            peak = max(peak, live)
            if next_issue < len(jobs):
                after = jobs[next_issue]
                earliest = tick + 1 + after.preparation
                if after.new_contraction:
                    contraction_start = earliest
        if reorder:
            while waiting and waiting[0][0] <= tick:
                _, index = heappop(waiting)
                heappush(ready, index)
        if align_job is None:
            if reorder and ready:
                align_job = heappop(ready)
            elif not reorder and waiting and waiting[0][0] <= tick:
                _, align_job = waiting.popleft()
            if align_job is not None:
                align_end = tick + 1
        if completed == len(jobs):
            break
        later = []
        if next_issue < len(jobs) and live < depth:
            later.append(earliest)
        if align_job is not None:
            later.append(align_end)
        elif waiting:
            later.append(waiting[0][0])
        if update_job is not None:
            later.append(update_end)
        tick = min(x for x in later if x > tick)

    open_intervals = defaultdict(int)
    returned = {}
    link = 0
    for target, now in sorted(accumulation_ends.items(), key=lambda item: (item[1], item[0])):
        link = max(link, now) + 4
        returned[target] = link
        open_intervals[accumulation_starts[target]] += 1
        open_intervals[link] -= 1
    peak_accumulators = peak_overlap(open_intervals)
    norm_inputs = defaultdict(list)
    for (tile, panel, time), when in returned.items():
        norm_inputs[tile, time].append(when)
    norm = 0
    receiver = defaultdict(int)
    for group in sorted(norm_inputs.values(), key=max):
        start = max(norm, max(group))
        for when in group:
            receiver[when] += 1
            receiver[start] -= 1
        norm = start + 4
    peak_receiver = peak_overlap(receiver)
    pooled = defaultdict(int, open_intervals)
    for boundary, change in receiver.items():
        pooled[boundary] += change
    for begin, end in zip(issue, finish, strict=True):
        pooled[begin] += 1
        pooled[end] -= 1
    prep_and_issue = sum(job.preparation for job in jobs) + len(jobs) - 1
    info = dict(matrix_last=issue[-1], stall_ticks=issue[-1] - prep_and_issue,
                local_done=max(finish), normalization_done=norm, peak_credits=peak,
                peak_accumulator_bytes=peak_accumulators * VECTOR_BYTES,
                peak_join_bytes=peak_receiver * VECTOR_BYTES,
                peak_pooled_bytes=peak_overlap(pooled) * VECTOR_BYTES,
                returned_bytes=len(returned) * VECTOR_BYTES,
                array_segments=len(jobs), vector_updates=sum(len(x.destinations) for x in jobs))
    return info, (issue, align, finish)


def controls():
    checked = 0
    for delay, depths, fanout, masks in product(range(4), range(1, 5), (1, 2), product((1, 2), repeat=3)):
        sequence = tuple(Job(int(i == 0), i == 0, delay if i == 0 else 0,
                             tuple((0, 0, t) for t in range(count))) for i, count in enumerate(masks))
        _, events = local_service(sequence, depths, fanout, False)
        assert events == closed_fifo(sequence, depths, fanout)
        unstalled, free_events = local_service(sequence, len(sequence), fanout, False)
        entries = free_events[0]
        work_floor, release_floor = credit_lower_bounds(sequence, entries, fanout)
        costs = [service_ticks(job, fanout) for job in sequence]
        work = max(sum(costs[j:i + 1]) - (entries[i] - entries[j])
                   for i in range(len(sequence)) for j in range(i + 1))
        assert work_floor == (work + max(costs) - 1) // max(costs)
        assert max(work_floor, release_floor) <= unstalled["peak_credits"]
        checked += 1
    sequence = tuple(Job(0, i == 0, 12 if i == 0 else 0, ((0, 0, 0),)) for i in range(5))
    fifo, _ = local_service(sequence, 3, 1, False)
    ready, _ = local_service(sequence, 3, 1, True)
    assert ready["local_done"] < fifo["local_done"] and ready["stall_ticks"] < fifo["stall_ticks"]
    return checked + 1


def audit(spec):
    by_layer = defaultdict(list)
    for layer, call in spec["pairs"]:
        blob = load(spec, f"{spec['capture']}/samples/call-{call:04d}.npz")
        by_layer[layer].extend(source_tiles(blob))
    records = []
    for layer, tiles in sorted(by_layer.items()):
        for route, order, cache, late in product(("im2col", "winograd"), ("tile-major", "panel-major"), (16, 63), (0, 12)):
            jobs, bytes_work = get_work(tiles, route, order, cache, late)
            for fanout in (1, 2):
                no_stall, events = local_service(jobs, len(jobs), fanout, False)
                assert events == closed_fifo(jobs, len(jobs), fanout)
                assert no_stall["stall_ticks"] == 0
                consecutive_slots = no_stall["peak_credits"]
                workload_floor, not_ready_floor = credit_lower_bounds(jobs, events[0], fanout)
                assert max(workload_floor, not_ready_floor) <= consecutive_slots
                for depth, reorder in product((2, 8, 32), (False, True)):
                    run, schedule = local_service(jobs, depth, fanout, reorder)
                    if not reorder:
                        assert (run["stall_ticks"] == 0) == (depth >= consecutive_slots)
                        if depth == 8:
                            assert schedule == closed_fifo(jobs, depth, fanout)
                    else:
                        assert run["local_done"] >= max(schedule[0]) + DOT_LATENCY + 2
                    if depth < max(workload_floor, not_ready_floor):
                        assert run["stall_ticks"] > 0
                    records.append(dict(layer=layer, route=route, order=order, rhs_capacity=cache, sideband_delay=late,
                                        fanout=fanout, depth=depth, reorder=reorder,
                                        fifo_no_stall_credits=consecutive_slots,
                                        workload_credit_floor=workload_floor, unavailable_credit_floor=not_ready_floor,
                                        external_partial_link_floor=4 * len(jobs), **bytes_work, **run))
    assert len(records) == 576
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checked = controls()
    records = audit(json.loads(PROTOCOL.read_bytes()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(controls=checked, records=records)) + "\n")
    print(f"Verified {checked} small calendars and {len(records)} archived-shape service profiles.")


if __name__ == "__main__":
    main()
