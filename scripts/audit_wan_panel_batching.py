"""Audit panel batching with shared result storage and vector service."""

import argparse
from collections import Counter, defaultdict
from heapq import heappop, heappush
from itertools import product
import json
from pathlib import Path

from audit_learned_wan_rhs_scales import PROTOCOL, load, source_tiles
from audit_wan_partial_service import DOT_LATENCY, VECTOR_BYTES, Job, get_work, local_service, service_ticks


RETURN_TICKS = 4
NORM_TICKS = 4


def batch_visits(tiles, size, alternate):
    for batch, start in enumerate(range(0, tiles, size)):
        panels = (1, 0) if alternate and batch % 2 else (0, 1)
        for panel, tile in product(panels, range(start, min(start + size, tiles))):
            yield tile, panel


def first_eligible(updates, jobs, owners, size):
    for index, partial in enumerate(updates):
        required = sum(target not in owners for target in jobs[partial].destinations)
        if len(owners) + required <= size:
            return index
    return None


def live_schedule(jobs, depth, fanout, size, mode):
    """The destination reservation moves with the result until the join starts."""
    owners = set()
    returned_waiting = set()
    necessary = Counter(target for job in jobs for target in job.destinations)
    total_norms = len({(tile, time) for tile, _, time in necessary})
    assert 2 * total_norms == len(necessary)
    waiting_headers, ready_headers = [], []
    updates, returns, norms = [], [], []
    align_job = vector_job = link_job = norm_job = None
    align_end = vector_end = link_end = norm_end = 0
    next_issue = live = completed_norms = tick = 0
    earliest = block_begin = jobs[0].preparation
    peak_result = peak_join = peak_local_credits = peak_combined = 0
    vector_ticks = normal_ticks = blocked_updates = 0
    last_issue = None
    first_vector_start = None

    while completed_norms < total_norms:
        if vector_job is not None and tick == vector_end:
            for target in jobs[vector_job].destinations:
                necessary[target] -= 1
                if necessary[target] == 0:
                    heappush(returns, (tick, target))
            vector_job = None
            live -= 1
        if norm_job is not None and tick == norm_end:
            norm_job = None
            completed_norms += 1
        if link_job is not None and tick == link_end:
            tile, panel, time = link_job
            assert link_job in owners
            returned_waiting.add(link_job)
            if (tile, 1 - panel, time) in returned_waiting:
                heappush(norms, (tick, (tile, time)))
            link_job = None
        if align_job is not None and tick == align_end:
            updates.append(align_job)
            align_job = None
        if link_job is None and returns:
            _, link_job = heappop(returns)
            link_end = tick + RETURN_TICKS

        eligible = first_eligible(updates, jobs, owners, size)
        allow_norm = mode == "independent" or vector_job is None and (mode == "normalize-first" or eligible is None)
        if norms and norm_job is None and allow_norm:
            _, norm_job = heappop(norms)
            tile, time = norm_job
            for panel in range(2):
                target = (tile, panel, time)
                owners.remove(target)
                returned_waiting.remove(target)
            norm_end = tick + NORM_TICKS
            normal_ticks += NORM_TICKS
            eligible = first_eligible(updates, jobs, owners, size)
        if vector_job is None and (mode == "independent" or norm_job is None):
            if eligible is not None:
                vector_job = updates.pop(eligible)
                owners.update(jobs[vector_job].destinations)
                duration = service_ticks(jobs[vector_job], fanout)
                vector_end = tick + duration
                vector_ticks += duration
                if first_vector_start is None:
                    first_vector_start = tick
            elif updates:
                blocked_updates += 1

        if next_issue < len(jobs) and earliest <= tick and live < depth:
            job = jobs[next_issue]
            released = max(tick + DOT_LATENCY, block_begin + job.sideband_delay)
            heappush(waiting_headers, (released, next_issue))
            next_issue += 1
            live += 1
            last_issue = tick
            if next_issue < len(jobs):
                after = jobs[next_issue]
                earliest = tick + 1 + after.preparation
                if after.new_contraction:
                    block_begin = earliest
        while waiting_headers and waiting_headers[0][0] <= tick:
            _, index = heappop(waiting_headers)
            heappush(ready_headers, index)
        if align_job is None and ready_headers:
            align_job = heappop(ready_headers)
            align_end = tick + 1

        peak_result = max(peak_result, len(owners))
        peak_join = max(peak_join, len(returned_waiting))
        peak_local_credits = max(peak_local_credits, live)
        peak_combined = max(peak_combined, len(owners) + live)
        if completed_norms == total_norms:
            break
        events = []
        if next_issue < len(jobs) and live < depth:
            events.append(earliest)
        if align_job is not None:
            events.append(align_end)
        elif waiting_headers:
            events.append(waiting_headers[0][0])
        if vector_job is not None:
            events.append(vector_end)
        if link_job is not None:
            events.append(link_end)
        if norm_job is not None:
            events.append(norm_end)
        future = [event for event in events if event > tick]
        if not future:
            assert updates and first_eligible(updates, jobs, owners, size) is None
            return dict(deadlock=True, issued=next_issue, complete_norms=completed_norms,
                        held_panel_vectors=len(owners), held_partial_vectors=live,
                        held_join_vectors=len(returned_waiting), tick=tick)
        tick = min(future)

    assert not owners and not returned_waiting and not live and not any(necessary.values())
    assert next_issue == len(jobs)
    prep_and_issue = sum(job.preparation for job in jobs) + len(jobs) - 1
    assert last_issue is not None and last_issue >= prep_and_issue
    assert first_vector_start is not None
    shared_floor = first_vector_start + vector_ticks + normal_ticks
    if mode != "independent":
        assert tick >= shared_floor
    return dict(deadlock=False, finish=tick, matrix_stall=last_issue - prep_and_issue,
                peak_result_vectors=peak_result, peak_join_vectors=peak_join,
                peak_partial_vectors=peak_local_credits, peak_total_bytes=peak_combined * VECTOR_BYTES,
                vector_update_service=vector_ticks, normalization_service=normal_ticks,
                shared_work_floor=shared_floor if mode != "independent" else None,
                blocked_update_events=blocked_updates)


def controls():
    checked = 0
    for batch, lag, fanout, alternate in product((1, 2), (0, 4), (1, 2), (False, True)):
        for dual in (False, True):
            jobs = []
            for tile, panel in batch_visits(2, batch, alternate):
                for position in range(6):
                    dest = tuple((tile, panel, t) for t in (range(2) if dual else (position % 2,)))
                    jobs.append(Job(2 if position == 0 else 0, position == 0, lag if position == 0 else 0, dest))
            ref, _ = local_service(jobs, 3, fanout, True)
            actual = live_schedule(jobs, 3, fanout, 20, "independent")
            assert not actual["deadlock"]
            assert actual["finish"] == ref["normalization_done"]
            assert actual["matrix_stall"] == ref["stall_ticks"]
            assert actual["peak_partial_vectors"] == ref["peak_credits"]
            checked += 1
    jobs = tuple(Job(0, True, 0, ((tile, panel, 0), (tile, panel, 1)))
                 for tile, panel in batch_visits(2, 2, False) for _ in range(6))
    assert live_schedule(jobs, 3, 2, 5, "normalize-first")["deadlock"]
    assert not live_schedule(jobs, 3, 2, 6, "normalize-first")["deadlock"]
    return checked + 2


def audit(spec):
    by_layer = defaultdict(list)
    for layer, call in spec["pairs"]:
        blob = load(spec, f"{spec['capture']}/samples/call-{call:04d}.npz")
        by_layer[layer].extend(source_tiles(blob))
    profiles = []
    for layer, tiles in sorted(by_layer.items()):
        for route, batch, alternate in product(("im2col", "winograd"), (1, 2, 4, 8), (False, True)):
            jobs, demand = get_work(tiles, route, None, 63, 12, batch_visits(len(tiles), batch, alternate))
            batch_count = (len(tiles) + batch - 1) // batch
            blocks = 27 if route == "im2col" else 36
            expected_fills = 2 if route == "im2col" else batch_count + 1 if alternate else 2 * batch_count
            assert demand["rhs_misses"] == blocks * expected_fills
            pool_floor = 2 * batch + (1 if route == "im2col" else 2)
            for fanout in (1, 2):
                previous, _ = local_service(jobs, 8, fanout, True)
                for pool, mode in product((2, 4, 6, 10, 18), ("independent", "normalize-first", "updates-first")):
                    record = live_schedule(jobs, 8, fanout, pool, mode)
                    if pool < pool_floor:
                        assert record["deadlock"]
                    if pool == 18 and mode == "independent":
                        assert not record["deadlock"] and record["finish"] == previous["normalization_done"]
                        assert record["matrix_stall"] == previous["stall_ticks"]
                    profiles.append(dict(layer=layer, route=route, batch=batch, alternate=alternate,
                                         fanout=fanout, result_pool=pool, mode=mode, pool_floor=pool_floor,
                                         **demand, **record))
    assert len(profiles) == 1440
    return profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checked = controls()
    profiles = audit(json.loads(PROTOCOL.read_bytes()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(controls=checked, profiles=profiles)) + "\n")
    print(f"Verified {checked} small calendars and {len(profiles)} shared-result and vector profiles.")


if __name__ == "__main__":
    main()
