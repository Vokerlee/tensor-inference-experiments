"""Verify throughput bounds for one buffer shared by active and prefetched lines."""

import argparse
from collections import Counter
import gzip
from itertools import accumulate, combinations, product
import json
from pathlib import Path

from audit_wan_source_transactions import archived_reads, ceiling, source_batches


def obligations(sizes, overlaps):
    """First and last uses, assuming every line has a contiguous run of users."""
    first = tuple(size - overlap for size, overlap in zip(sizes, (0, *overlaps), strict=True))
    last = tuple(size - overlap for size, overlap in zip(sizes, (*overlaps, 0), strict=True))
    return first, last


def earliest(first, last, work, rate, capacity):
    """Earliest completion with exact retention and arbitrary prefetch.

    Arrivals at the end of a tick count against capacity before that
    tick's retirement. All cold lines are available from the backing
    link at time zero. Loads are ordered by their first uses.
    """
    cold = sum(first)
    available = retired = clock = required = waits = 0
    for new, released, ticks in zip(first, last, work, strict=True):
        required += new
        if required - retired > capacity:
            return None
        delay = ceiling(max(0, required - available), rate)
        clock += delay
        waits += delay
        available = min(available + rate * (delay + ticks), retired + capacity, cold)
        clock += ticks
        retired += released
    return clock, waits


def minimum_without_stalls(first, last, work, rate):
    """Minimum capacity at the earliest startup and contiguous batch starts."""
    start = ceiling(first[0], rate)
    span_limit = 0
    capacity = 0
    prior_retirements = (0, 0, *accumulate(last))
    for demand, retired_before_boundary, ticks in zip(accumulate(first), prior_retirements[:len(first)], work, strict=True):
        link_supplied = rate * start
        if demand > link_supplied:
            return None
        span_limit = max(span_limit, link_supplied - retired_before_boundary)
        capacity = max(capacity, demand - link_supplied + span_limit)
        start += ticks
    return capacity


def masks_for_run(length, left, right):
    return tuple(left <= index <= right for index in range(length))


def literal_calendar(demands, work, rate, capacity):
    """Independent small identity-level enumeration of load, launch and idle."""
    all_lines = set().union(*demands)
    suffix = [set().union(*demands[index:]) for index in range(len(demands))]
    states = {(frozenset(), 0, 0)}
    for end in range(1, sum(work) + len(all_lines) + 1):
        following = set()
        for loaded, batch, remaining in states:
            room = capacity - len(loaded & suffix[batch])
            choices = all_lines - loaded
            possible_work = {remaining}
            if remaining == 0 and demands[batch] <= loaded:
                possible_work.add(work[batch])
            for count in range(min(room, rate, len(choices)) + 1):
                for fetched in combinations(choices, count):
                    for active in possible_work:
                        if active == 1 and batch + 1 == len(demands):
                            return end
                        following.add((loaded.union(fetched), batch + int(active == 1), max(0, active - 1)))
        states = following
    return None


def controls():
    cases = 0
    for length in (2, 3):
        runs = [masks_for_run(length, a, b) for a in range(length) for b in range(a, length)]
        for histories in product(runs, repeat=2):
            demands = [{line for line, history in enumerate(histories) if history[index]} for index in range(length)]
            if any(not request for request in demands):
                continue
            sizes = tuple(map(len, demands))
            overlaps = tuple(len(left & right) for left, right in zip(demands[:-1], demands[1:], strict=True))
            first, last = obligations(sizes, overlaps)
            for work, rate, capacity in product(product((1, 2), repeat=length), (1, 2), (1, 2)):
                expected = literal_calendar(demands, work, rate, capacity)
                result = earliest(first, last, work, rate, capacity)
                assert (result[0] if result is not None else None) == expected
                need = minimum_without_stalls(first, last, work, rate)
                target = ceiling(first[0], rate) + sum(work)
                assert (need is not None and capacity >= need) == (expected == target)
                cases += 1
    # A two-line batch fits alone, but transitioning immediately requires
    # holding the union of the old and new batch before the old lines retire.
    first, last = obligations((2, 2), (1,))
    assert earliest(first, last, (1, 1), 2, 2) == (4, 2)
    assert earliest(first, last, (1, 1), 2, 3) == (3, 1)
    assert minimum_without_stalls(first, last, (1, 1), 2) == 3
    # At this rate and earliest startup the cumulative demand is infeasible
    # even with unlimited staging.
    assert minimum_without_stalls((2, 3), (2, 3), (1, 1), 1) is None
    return cases + 2


def summarize(batches, beat, link_bytes, pixels_per_tick):
    totals = Counter()
    capacities = (128, 256, 512, 768, 1024, 1536, 2048)
    budgets = {kib: Counter() for kib in capacities}
    rate = link_bytes // beat
    for nframes, pixels, batch, profile in batches:
        assert profile["common_slabs"]
        sizes = tuple(nframes * count for count in profile["batch_lines"])
        overlaps = tuple(nframes * count for count in profile["carry"])
        first, last = obligations(sizes, overlaps)
        assert sum(first) == sum(last) == profile["cold"] * nframes
        work = tuple(ceiling(min(batch, pixels - start), pixels_per_tick) for start in range(0, pixels, batch))
        assert sum(work) == ceiling(pixels, pixels_per_tick)
        minimum_fit = max(sizes)
        totals["max_working_bytes"] = max(totals["max_working_bytes"], minimum_fit * beat)
        cold = sum(first) * beat
        baseline = sum(ceiling(count, rate) for count in first) + sum(work)
        minimum_contiguous = minimum_without_stalls(first, last, work, rate)
        totals.update(calls=1, cold_bytes=cold, batch_work_ticks=sum(work), serialized_ticks=baseline)
        if minimum_contiguous is not None:
            totals["max_contiguous_bytes"] = max(totals["max_contiguous_bytes"], minimum_contiguous * beat)
            totals["link_feasible_calls"] += 1
        for kib, profile_totals in budgets.items():
            lines = kib * 1024 // beat
            result = earliest(first, last, work, rate, lines)
            assert (result is None) == (lines < minimum_fit)
            if result is None:
                continue
            finish, wait = result
            startup = ceiling(first[0], rate)
            contiguous = finish == startup + sum(work)
            assert contiguous == (minimum_contiguous is not None and lines >= minimum_contiguous)
            assert startup + sum(work) <= finish <= baseline and finish == wait + sum(work)
            profile_totals.update(feasible_calls=1, contiguous_calls=int(contiguous),
                                  finish_ticks=finish, startup_ticks=startup,
                                  post_start_wait_ticks=wait - startup)
    return dict(summary=totals, capacities_kib=budgets)


def experiment():
    records = {}
    for parent_run, native_batch, bits, key, visits, frames, backing in archived_reads():
        profiles = {}
        for grouping, beat, batches in source_batches(visits, frames, bits, native_batch):
            for link, work in product((4096, 16384), (16, 32)):
                profile = summarize(batches, beat, link, work)
                assert profile["summary"]["cold_bytes"] == backing["external_read_bytes"]
                profiles[f"{grouping}/{link}/{work}"] = profile
        records[f"{bits}/{key}"] = profiles
    return dict(parent_run=parent_run, native_batch=native_batch, controls=controls(), records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(Path.cwd() / "results")
    result = experiment()
    payload = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"Verified {result['controls']} calendar controls on {len(result['records'])} cache cases.")


if __name__ == "__main__":
    main()
