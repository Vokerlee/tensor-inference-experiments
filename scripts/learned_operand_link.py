"""Replay a protected learned GEMM cohort with packing on either side of the feed."""

import argparse
import gzip
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

from bf16_operand_extension import study_extensions
from learned_protected_cohorts import releases
from ltx_operand_link import transport
from ltx_resident_context_replay import ROOT, parent
from operand_link_reservation import Operand, controls, deadline_witnesses, occupy, replay, UNIT, WIDE_HALF
from paired_prefix_service import observer
from reserved_operand_extension import controls as extension_controls, reserve, split_controls, split_reserve
from protected_cohort_schedule import Profile, simulate


PARENT = ROOT / "reports/statistics/2026-12-17-protected-cohort-schedule"
POLICIES = ("wide", "post", "wait", "eager", "cutoff")


def ceil_div(a, b):
    return -(-a // b)


def feed_calendar(reads, bandwidth, matrix_ticks, aligned):
    """Build wide issue deadlines from work-conserving ordered feed and matrix."""
    count = len(reads)
    unpriced = simulate(reads, [False] * (count // 2), Profile(matrix_ticks=matrix_ticks), observe=False)
    units = bandwidth // UNIT
    wide = occupy(WIDE_HALF, units, aligned)
    ready = defaultdict(list)
    release = defaultdict(list)
    clocks = []
    feed = clock = 0
    order = []
    for row, step, width, _, _ in unpriced["trace"]:
        assert width == 1
        stamp = reads[row][8 * step + 7]
        feed = max(feed, stamp * units) + wide
        start = max(clock, ceil_div(feed, units))
        clock = start + matrix_ticks
        edge = row, step // 2
        order.append((edge, step % 2, start))
        release[edge].append(stamp)
        ready[edge].append(start)
        clocks.append(clock)
    return dict(order=order, release=release, ready=ready, matrix=clock,
                left_anchor={row: ready[row, 2][1] + matrix_ticks for row in range(0, count, 2)},
                right_prefix={row: ready[row, 1][1] + matrix_ticks for row in range(1, count, 2)})


def decisions(calendar, rate, guard, cast, return_delay):
    """Use a shared source observer with conservative all-wide anchor times."""
    tasks = []
    for row, prefix_end in calendar["right_prefix"].items():
        left, right = calendar["release"][row, 2]
        stamp = max(prefix_end, calendar["left_anchor"][row - 1]) + return_delay
        tasks.extend(((left, row, 128), (right, row, 128), (right + cast, row, 256), (stamp, row, 384)))
    ends = {}
    cursor = 0
    for stamp, row, work in sorted(tasks):
        cursor = max(cursor, stamp * rate) + work
        ends[row] = ceil_div(cursor, rate) + guard
    return ends


def scheduled(calendar, masks, report_times):
    rows = []
    keys = sorted(calendar["release"])
    for row, block in keys:
        left, right = calendar["release"][row, block]
        d0, d1 = calendar["ready"][row, block]
        eligible = row % 2 == 1 and block == 2
        decision = report_times[row] if eligible else d0
        rows.append(Operand(left, right, d0, d1, decision, eligible and masks[row // 2], eligible))
    return rows, keys


def reclaim(calendar, result, keys, matrix_ticks):
    """Replay valid earlier issues without advancing any required guard."""
    by_key = dict(zip(keys, result["arrivals"], strict=True))
    start = end = 0
    for edge, half, _ in calendar["order"]:
        arrivals = by_key[edge]
        if half and len(arrivals) == 1:
            continue
        start = max(end, arrivals[half])
        assert start <= calendar["ready"][edge][half]
        end = start + matrix_ticks
    return end


def outcomes(calendar, operands, keys, bandwidth, ticks, cast, aligned, sideband):
    rows = {}
    for mode in POLICIES:
        result = replay(operands, bandwidth, mode, cast, aligned, sideband)
        end = reclaim(calendar, result, keys, ticks)
        assert end <= calendar["matrix"]
        selected = set(result["accepted"])
        assert all(operands[i].admitted and operands[i].eligible for i in selected)
        rows[mode] = {k: v for k, v in result.items() if k != "arrivals"} | dict(matrix=end)
    return rows


def learned():
    capture, digest = parent(PARENT, "report.json.gz")
    numerical = capture["source"]["pairs"]
    rows = []
    group = 4
    for schedule, link, ticks in product(("resident", "split"), (128, 256), (1, 4)):
        inputs = releases(group, schedule)
        for aligned, sideband in ((False, False), (True, False), (True, True)):
            cal = feed_calendar(inputs, link, ticks, aligned)
            ready = decisions(cal, 128, 4, 2, 1)
            seen = set()
            for start in range(0, len(numerical), group):
                pair_group = numerical[start:start + group]
                mask = tuple(next(v for v in pair["verdicts"] if
                                  (v["low"], v["high"], v["divisor"]) == (0, 1, 64))["accepted"]
                             for pair in pair_group)
                if mask in seen:
                    continue
                seen.add(mask)
                operands, keys = scheduled(cal, mask, ready)
                cost = outcomes(cal, operands, keys, link, ticks, 2, aligned, sideband)
                rows.append(dict(arrivals=schedule, bytes_per_tick=link, issue_ticks=ticks, aligned=aligned,
                                 sideband=sideband, matrix_deadline=cal["matrix"], mask=mask, first_group=start // group,
                                 ready=list(ready.values()), results=cost))
    return dict(parent=digest, records=rows)



def exact_extension_check(item, row, bandwidth, cast, aligned, sideband):
    """Optimistic per-packet deadline check for a conditional exact extension.

    Other packets and decoder service are removed. A failure at this
    earliest possible schedule is a deadline miss for the tested
    packed-first, suffix-after-report policy, at its declared lengths.
    """
    prefix = 256 if sideband else 260
    prefix_end = item.right_ready + cast + int(sideband) + ceil_div(prefix, bandwidth)
    left, right = row["half_suffix_bytes"]
    start = max(prefix_end, item.decision)
    left_end = start + ceil_div(left, bandwidth)
    right_end = (left_end + ceil_div(right, bandwidth) if aligned
                 else start + ceil_div(left + right, bandwidth))
    return dict(left=left_end, right=right_end, bytes=prefix + left + right + 4 * int(sideband),
                feasible=left_end <= item.first_issue and right_end <= item.last_issue)


def recheck_late_guard(extensions):
    capture, digest = parent(PARENT, "report.json.gz")
    numerical = capture["source"]["pairs"]
    by_row = {row["row"]: row for row in extensions["learned"]["rows"]}
    inputs = releases(4, "resident")
    records = []
    for bandwidth, ticks, delay, (aligned, sideband) in product((128, 256), (1, 4), (0, 2, 4, 8),
                                                               ((False, False), (True, True))):
        cal = feed_calendar(inputs, bandwidth, ticks, aligned)
        stamps = {row: ready + delay for row, ready in decisions(cal, 128, 4, 2, 1).items()}
        for start in range(0, len(numerical), 4):
            pair_group = numerical[start:start+4]
            mask = tuple(next(v for v in pair["verdicts"] if
                              (v["low"], v["high"], v["divisor"]) == (0, 1, 64))["accepted"]
                         for pair in pair_group)
            operands, keys = scheduled(cal, mask, stamps)
            output = outcomes(cal, operands, keys, bandwidth, ticks, 2, aligned, sideband)
            fallbacks = []
            lengths = {}
            for index, (item, (row, _)) in enumerate(zip(operands, keys, strict=True)):
                if item.eligible:
                    reference = by_row[pair_group[row // 2]["right"]]
                    lengths[index] = reference["half_suffix_bytes"]
                if item.eligible and not item.admitted:
                    reference = by_row[pair_group[row // 2]["right"]]
                    fallbacks.append(dict(capture_row=reference["row"],
                                          **exact_extension_check(item, reference, bandwidth, 2, aligned, sideband)))
            embedded = reserve(operands, lengths, bandwidth, 2, aligned, sideband)
            embedded["matrix"] = reclaim(cal, embedded, keys, ticks)
            embedded.pop("arrivals")
            split = split_reserve(operands, lengths, bandwidth, 2, aligned, sideband)
            split["matrix"] = reclaim(cal, split, keys, ticks)
            split.pop("arrivals")
            records.append(dict(bandwidth=bandwidth, issue_ticks=ticks, guard_delay=delay,
                                aligned=aligned, sideband=sideband, cohort=start//4, mask=mask,
                                matrix_deadline=cal["matrix"], results=output, extensions=fallbacks, embedded=embedded, split_embedded=split))
    return dict(parent=digest, records=records)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = controls()
    shared_prefix_checks = extension_controls()
    extension = study_extensions()
    report = dict(controls=checks, gemm=learned(), extension=extension, convolution=transport(),
                  pressure=recheck_late_guard(extension), witnesses=deadline_witnesses(),
                  extension_controls=shared_prefix_checks, split_controls=split_controls())
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(
        json.dumps(report, allow_nan=False).encode(), mtime=0))
    print(f"Verified {checks} link controls and {len(report['gemm']['records'])} learned deadline profiles.")


if __name__ == "__main__":
    main()
