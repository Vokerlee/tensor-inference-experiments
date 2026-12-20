"""Check whether write posting can replace separate RHS banks in a frozen SANA schedule."""

import argparse
from bisect import bisect_right
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from sana_qkv_feeder_banks import (
    BANKS, GROUP, INPUT, NATIVE, REPORTS, TIMED, TILE, BankCalendar, Shape,
    build_feeder, phased_tail, physical_chunks, serviced,
)
from residual_layer_placement import ARGUMENT_CAPACITY, BANK_WORD, RHS_BLOCK


ARCHIVE = REPORTS / "2026-12-20-sana-qkv-feeder-banks/result.json.gz"
BUNDLES = (1, 2, 4, 8)


class TracedCalendar(BankCalendar):
    def audit_banks(self, started, finished, resources, shape):
        super().audit_banks(started, finished, resources, shape)
        self.timeline = tuple(zip(started, finished, strict=True))
        self.trace = [
            (started[j], finished[j], j, sum(1 << bank for bank in {b for _, b in lanes}))
            for j, lanes in resources.items()
        ]


def restore(shape, fixed, profile, tail, plans, checks, cap, route, topology):
    width = tail["panel_group"]

    def calendar(*args):
        cal = TracedCalendar(*args)
        cal.argument_bytes = TILE * shape.panels * BANK_WORD + width * shape.panels * RHS_BLOCK
        cal.route = route
        return cal

    order = fixed["order"]
    built = build_feeder(shape, plans[order], checks[order], profile, tail, fixed["quota"],
                         fixed["kept"], cap, 128, route != "storage", False,
                         shared_rebuild=True, calendar_type=calendar, loader_type=physical_chunks)
    cal, suffix, config = built
    cal.assign_matrix_addresses(shape, width)
    record = serviced(cal, fixed["policy"], topology, shape)
    assert dict(**config, **record, mode=route, export=record["finish"] + suffix) == fixed
    return cal


def split_trace(cal):
    writers, fixed = [], []
    for start, finish, job, mask in cal.trace:
        lane, _, kind, _ = cal.tasks[job]
        address, size, mode, _ = cal.accesses[job]
        if lane == "dma" and mode == "write":
            assert not cal.internal_moves.get(job) and address % GROUP == size % GROUP == 0
            words = size // GROUP
            rate = cal.rates["dma"] // GROUP
            arrival = finish - (-(-words // rate))
            assert start <= arrival and cal.rates["dma"] == rate * GROUP
            writers.append((arrival, finish, kind, address // GROUP, words, rate))
        else:
            fixed.append((start, finish, kind, mask))
    return sorted(writers), sorted(fixed)


def fixed_locks(fixed):
    """Keep immutable read and non-DMA intervals on the merged bank domain."""
    intervals = [[] for _ in range(BANKS)]
    live = [[] for _ in range(BANKS)]
    conflicts = Counter()
    for start, end, kind, mask in fixed:
        for bank, spans in enumerate(intervals):
            if not mask & (1 << bank):
                continue
            live[bank] = [(stop, old) for stop, old in live[bank] if stop > start]
            for other_end, other in live[bank]:
                conflicts[" / ".join(sorted((kind, other)))] += min(end, other_end) - start
            live[bank].append((end, kind))
            spans.append((start, end, kind))
    return intervals, conflicts


def calendar_for_window(start, end, fixed, ends):
    busy = bytearray(end - start)
    for bank, spans in enumerate(fixed):
        bit = 1 << bank
        pos = bisect_right(ends[bank], start)
        for index in range(pos, len(spans)):
            left, right, _ = spans[index]
            if left >= end:
                break
            for tick in range(max(left, start) - start, min(end, right) - start):
                busy[tick] |= bit
    return busy


def settled_write(busy, base, words, rate):
    """Maximal progress with independent bank queues and fixed publication end."""
    queue = [0] * BANKS
    written = 0
    peak = 0
    bank_peaks = [0] * BANKS
    for tick, mask in enumerate(busy):
        offset = tick * rate
        for word in range(offset, min(offset + rate, words)):
            queue[(base + word) % BANKS] += 1
        for bank, depth in enumerate(queue):
            if depth and not (mask & (1 << bank)):
                queue[bank] -= 1
                written += 1
            bank_peaks[bank] = max(bank_peaks[bank], queue[bank])
        peak = max(peak, sum(queue))
    assert written + sum(queue) == words
    return peak, words - written, bank_peaks


def fixed_bundle(busy, base, words, rate, bundle):
    # The wide interface already publishes one full bank stripe per beat.
    bundle = max(bundle, rate)
    for offset in range(0, words, bundle):
        count = min(words - offset, bundle)
        tick = (offset + count - 1) // rate
        mask = sum(1 << ((base + offset + i) % BANKS) for i in range(count))
        if mask & busy[tick]:
            return False
    return True


def audit(cal):
    writers, immutable = split_trace(cal)
    fixed, conflicts = fixed_locks(immutable)
    # Multiple immutable requests to one bank cannot be repaired by postings.
    # Do not use ordered interval endpoint queries in that case.
    if conflicts:
        return dict(immutable_bank_conflicts=dict(conflicts), writers=len(writers))
    ends = [[end for _, end, _ in spans] for spans in fixed]
    assert all(a[1] <= b[0] for a, b in zip(writers, writers[1:]))
    bank_peaks = [0] * BANKS
    result = dict(immutable_bank_conflicts={}, writers=len(writers), fixed_bundle_failures=Counter(),
                  posted_deadline_failures=Counter(), peak_posted_bytes=0, unwritten_bytes=0)
    worst = None
    for start, end, kind, base, words, rate in writers:
        activity = calendar_for_window(start, end, fixed, ends)
        if not any(activity):
            continue
        peak, missed, peaks = settled_write(activity, base, words, rate)
        bank_peaks = [max(old, new) for old, new in zip(bank_peaks, peaks, strict=True)]
        result["peak_posted_bytes"] = max(result["peak_posted_bytes"], peak * GROUP)
        for bundle in BUNDLES:
            if not fixed_bundle(activity, base, words, rate, bundle):
                result["fixed_bundle_failures"][bundle] += 1
        if missed:
            result["posted_deadline_failures"][kind] += 1
            result["unwritten_bytes"] += missed * GROUP
            row = dict(task=kind, start=start, end=end, transfer_bytes=words * GROUP,
                       busy_bank_ticks=sum(mask.bit_count() for mask in activity),
                       unwritten_bytes=missed * GROUP, peak_posted_bytes=peak * GROUP)
            if worst is None or row["unwritten_bytes"] > worst["unwritten_bytes"]:
                worst = row
    # The static route uses no normalization staging. On the streaming
    # route use the declared end of its two argument staging regions.
    used = cal.scratch_limit if cal.route == "streaming" else cal.argument_bytes
    queue_bytes = GROUP * sum(bank_peaks)
    headroom = ARGUMENT_CAPACITY - used
    return dict(result, worst=worst, bank_queue_bytes=[GROUP * n for n in bank_peaks],
                dedicated_queue_bytes=queue_bytes, argument_headroom=headroom,
                legal_with_dedicated_payload=(queue_bytes <= headroom
                                              and not result["posted_deadline_failures"]))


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
        profile = next(r for r in timed["results"] if r["ports"] == ports)
        tail = phased_tail(shape, native["geometry"], profile)
        checks = {r["order"]: r for r in profile["comparison"]}
        for case in record["results"]:
            choices = {"storage": case["static"]}
            stream = case["remat"]["streaming"]["protected"]
            if stream is not None:
                choices["streaming"] = stream
            for route, fixed in choices.items():
                cal = restore(shape, fixed, profile, tail, plans, checks, case["cap"], route, topology)
                observation = audit(cal)
                if topology == "unified":
                    assert not observation["immutable_bank_conflicts"]
                    assert not observation["posted_deadline_failures"]
                    assert not observation["fixed_bundle_failures"]
                results.append(dict(ports=ports, topology=topology, cap=case["cap"], route=route,
                                    endpoints={k: fixed[k] for k in ("raw_export", "tile_zero", "export")},
                                    **observation))
    args.output.write_text(json.dumps(dict(archive_sha256=sha256(archive).hexdigest(),
                                           cases=results), sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
