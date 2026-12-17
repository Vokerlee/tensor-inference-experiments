"""Check timely runtime information against original wide operand deadlines."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
import gzip
from itertools import combinations, product
import json
from pathlib import Path

from learned_operand_link import decisions, feed_calendar, scheduled
from learned_protected_cohorts import releases
from ltx_operand_link import deadlines
from ltx_resident_context_replay import ROOT, parent
from operand_link_reservation import Message, latest, update
from protected_metadata_link import IntervalCredit, Phase, fixed_credit, latest_opening, mirrored_budget


REPORTS = ROOT / "reports/statistics"
BEAT_BYTES = 16


def calendar(operands, bandwidth):
    mandatory = tuple(Message(i, part, ready, due, 256 // BEAT_BYTES)
                      for i, row in enumerate(operands)
                      for part, ready, due in (("left", row.left_ready, row.first_issue),
                                               ("right", row.right_ready, row.last_issue)))
    horizon = max(row.last_issue for row in operands)
    return bus(mandatory, bandwidth // BEAT_BYTES, horizon)


def bus(messages, capacity, horizon):
    frozen = latest(messages, 0, capacity, horizon)
    assert frozen is not None
    idle = tuple(capacity - sum(size for _, size in tick) for tick in frozen)
    return messages, capacity, horizon, IntervalCredit([capacity] * horizon, messages), idle


def place(bus_spec, phases):
    mandatory, capacity, horizon, credit, idle = bus_spec
    placed = credit.place(phases)
    frozen = fixed_credit(idle, phases)
    assert frozen is None or placed is not None
    if placed is None:
        return None, False
    locks = [Message(-1 - phase, "observation", tick, tick + 1, size)
             for phase, chunks in enumerate(placed) for tick, size in chunks]
    schedule = latest((*mandatory, *locks), 0, capacity, horizon)
    assert schedule is not None
    wide = [[(job, size) for job, size in tick if job.operand >= 0] for tick in schedule]
    return (placed, wide), frozen is not None


def brute(protected, capacities, phases):
    """Enumerate literal unit allocations, including delaying an optional beat."""
    slots = tuple(t for t, count in enumerate(capacities) for _ in range(count))

    def feasible(jobs, unused):
        if not jobs:
            return True
        first, *rest = jobs
        for picked in combinations(range(len(unused)), first.remaining):
            if all(first.ready <= unused[i] < first.due for i in picked):
                left = tuple(t for i, t in enumerate(unused) if i not in picked)
                if feasible(rest, left):
                    return True
        return False

    def chains(index, begin, unused):
        if index == len(phases):
            return () if feasible(protected, unused) else None
        step = phases[index]
        for picked in combinations(range(len(unused)), step.beats):
            stamps = tuple(unused[i] for i in picked)
            if all(max(step.release, begin + step.gap) <= t < step.deadline for t in stamps):
                # Any reserved slots after the last used slot are still eligible for
                # wide work. The next optional phase begins in a later tick.
                left = tuple(t for i, t in enumerate(unused) if i not in picked)
                tail = chains(index + 1, stamps[-1] + 1, left)
                if tail is not None:
                    return (stamps,) + tail
        return None

    return feasible(protected, slots), chains(0, 0, slots)


def controls():
    checked = 0
    horizon = 4
    windows = [(a, b) for a in range(horizon) for b in range(a + 1, horizon + 1)]
    for (a, b), (c, d), caps, gap, beats, opening in product(
            windows, windows, ((1, 1, 1, 1), (2, 0, 2, 1)), (0, 1), (1, 2), (0, 1)):
        jobs = (Message(0, "wide", a, b, 1), Message(1, "wide", c, d, 1))
        phases = Phase(beats, opening, horizon), Phase(1, 0, horizon, gap)
        wide_feasible, expected = brute(jobs, caps, phases)
        try:
            credit = IntervalCredit(caps, jobs)
        except ValueError:
            assert not wide_feasible
        else:
            assert wide_feasible
            actual = credit.place(phases)
            flattened = (tuple(tuple(t for t, size in phase for _ in range(size)) for phase in actual)
                         if actual is not None else None)
            assert flattened == expected
            reflected = mirrored_budget(caps, jobs)
            reverse_opening = latest_opening(reflected, phases)
            brute_openings = [t for t in range(opening, horizon)
                              if brute(jobs, caps, (replace(phases[0], release=t), *phases[1:]))[1] is not None]
            assert reverse_opening == max(brute_openings, default=None)
        checked += 1
    # A frozen latest schedule spends tick 1 on wide. Retiming wide to tick 0
    # is the only way to transmit a report whose release is 1 and deadline 2.
    fixture = bus((Message(0, "wide", 0, 2, 1),), 1, 2)
    result, frozen = place(fixture, (Phase(1, 1, 2),))
    assert result is not None and not frozen
    reflected = mirrored_budget((1, 1), ())
    assert latest_opening(reflected, (Phase(1, 0, 2, 1),)) == 1
    assert latest_opening(reflected, (Phase(1, 0, 2, 2),)) is None
    return checked + 3


def commit(bus_spec, schedule, candidate_index, operand, report):
    mandatory, capacity, horizon, _, _ = bus_spec
    already_sent = {}
    for tick in schedule[:report]:
        for job, size in tick:
            key = job.operand, job.part
            already_sent[key] = already_sent.get(key, 0) + size
    outstanding = update(mandatory, already_sent)
    keep = [job for job in outstanding if job.operand != candidate_index]
    # The converter prepares the optional packet speculatively at source;
    # release comes after both cast service and the actual report delivery.
    ready = max(report, operand.right_ready + 2)
    payload = Message(candidate_index, "packed", ready, operand.first_issue, -(-260 // BEAT_BYTES))
    alternate = latest((*keep, payload), report, capacity, horizon)
    if alternate is None:
        return None
    narrow_at = report + max(i for i, row in enumerate(alternate, 1)
                             if any(job.part == "packed" for job, _ in row))
    assert narrow_at <= operand.first_issue
    # Count the candidate's wide beats sent before a successful replacement.
    return dict(narrow_at=narrow_at, unused_wide_sent=sum(
        size for (i, _), size in already_sent.items() if i == candidate_index))


def gemm():
    data, digest = parent(REPORTS / "2026-12-17-protected-cohort-schedule", "report.json.gz")
    pairs = data["source"]["pairs"]
    fits = [next(v for v in pair["verdicts"]
                 if (v["low"], v["high"], v["divisor"]) == (0, 1, 64))["accepted"] for pair in pairs]
    assert len(fits) == 48 and sum(fits) == 35
    records = []
    for arrival, bandwidth, matrix, extra in product(("resident", "split"), (128, 256), (1, 4), (0, 2, 4)):
        baseline = feed_calendar(releases(4, arrival), bandwidth, matrix, False)
        stamps = {row: ready + extra for row, ready in decisions(baseline, 128, 4, 2, 1).items()}
        operands, keys = scheduled(baseline, [False] * 4, stamps)
        spec = calendar(operands, bandwidth)
        ordinary = latest(spec[0], 0, spec[1], spec[2])
        reflected = mirrored_budget([spec[1]] * spec[2], spec[0])
        for i, operand in enumerate(operands):
            if not operand.eligible:
                continue
            row, _ = keys[i]
            phases = (Phase(1, operand.decision, operand.first_issue),)
            shared, frozen = place(spec, phases)
            latest_report = latest_opening(reflected, (replace(phases[0], release=0),))
            assert (shared is not None) == (latest_report is not None and operand.decision <= latest_report)
            ideal_commit = (commit(spec, ordinary, i, operand, operand.decision)
                            if operand.decision <= operand.first_issue else None)
            actual_commit = None
            verdict_at = None
            if shared is not None:
                slots, wide = shared
                verdict_at = slots[0][-1][0] + 1
                actual_commit = commit(spec, wide, i, operand, verdict_at)
            members = list(range(row // 2, len(fits), 4))
            records.append(dict(arrivals=arrival, bandwidth=bandwidth, issue_ticks=matrix, extra=extra,
                                row=row, corpus_size=len(members), numerically_eligible=sum(fits[j] for j in members),
                                report_ready=operand.decision, deadline=operand.first_issue,
                                report_arrival=verdict_at, frozen_report=frozen,
                                latest_report_release=latest_report,
                                if_admitted_sideband=ideal_commit, if_admitted_shared=actual_commit))
    return dict(parent=digest, records=records)


def bits(rank, depth):
    return rank * (depth + 1) + 2 * (depth + 8)


def ceil_beats(value):
    return -(-value // (8 * BEAT_BYTES))


def convolution():
    meta, digest = parent(REPORTS / "2026-12-17-protected-metadata-allocation", "report.json.gz")
    link, transport = parent(REPORTS / "2026-12-17-operand-link-reservation", "report.json.gz")
    stops = defaultdict(Counter)
    for row in meta["records"]:
        key = row["route"], row["rank"]
        for depth in (2, 4, 6):
            def stop(entry):
                return 8 in entry["limits"][str(depth)]["never"]
            stops[key][depth, "original"] += stop(row["refinement"])
            stops[key][depth, "alternative"] += sum(map(stop, row["changed_refinement"]))
        stops[key]["original"] += 1
        stops[key]["alternative"] += len(row["changed_refinement"])
    records = []
    segments = [row for row in link["convolution"]["segments"]
                if not row["aligned"] and row["report_delay"] == 1 and row["rejected_mod3"] == 0]
    assert len(segments) == 120
    for row in segments:
        releases = tuple(row["release_ticks"])
        bandwidth = row["bytes_per_tick"]
        reserve, finish = deadlines(releases, bandwidth, False, 1)
        assert finish == row["wide_deadline"]
        mandatory = tuple(Message(i, part, release, due, 256 // BEAT_BYTES)
                          for i, (release, windows) in enumerate(zip(releases, reserve, strict=True))
                          for part, due in zip(("left", "right"), windows, strict=True))
        spec = bus(mandatory, bandwidth // BEAT_BYTES, max(reserve[-1]))
        route = "im2col" if row["lowering"] == "direct-im2col" else "winograd"
        reflected = mirrored_budget([spec[1]] * spec[2], spec[0])

        @lru_cache(maxsize=None)
        def probe(phases):
            result, frozen = place(spec, phases)
            earliest = phases[0].release
            opened = (replace(phases[0], release=0), *phases[1:])
            cutoff = latest_opening(reflected, opened)
            assert (result is not None) == (cutoff is not None and earliest <= cutoff)
            return result is not None, frozen, cutoff

        for rank, depth, anchor, target in product((16, 96), (2, 4, 6), ("prepared", "head"), (2, 5)):
            seen = releases[0] + 1 if anchor == "prepared" else reserve[0][0] + 2
            # Reserve one controller tick after full delivery.
            deadline = reserve[target][0] - 1
            full = ceil_beats(bits(rank, 10))
            coarse = ceil_beats(bits(rank, depth))
            suffix = ceil_beats(bits(rank, 10) - bits(rank, depth))
            full_fit, full_frozen, full_cutoff = probe((Phase(full, seen, deadline),))
            coarse_fit, _, _ = probe((Phase(coarse, seen, deadline),))
            for propagation in (0, 2):
                phases = (Phase(coarse, seen, deadline), Phase(1, 0, deadline, 1),
                          Phase(suffix, 0, deadline, propagation))
                pull, pull_frozen, pull_cutoff = probe(phases)
                assert not pull or coarse_fit
                recorded = stops[route, rank]
                cases = {kind: dict(samples=recorded[kind], stops=recorded[depth, kind],
                                    full_beats=recorded[kind] * full if full_fit else 0,
                                    pull_beats=(recorded[kind] * coarse
                                                + (recorded[kind] - recorded[depth, kind]) * (1 + suffix))
                                    if pull else 0)
                         for kind in ("original", "alternative")}
                records.append(dict(**{key: row[key] for key in ("operator", "region", "lowering", "arrivals")},
                                    bandwidth=bandwidth, rank=rank, depth=depth, anchor=anchor, target=target,
                                    propagation=propagation, ready=seen, deadline=deadline, full=full_fit,
                                    full_frozen=full_frozen, prefix=coarse_fit, pull=pull, pull_frozen=pull_frozen,
                                    full_latest_release=full_cutoff, pull_latest_release=pull_cutoff,
                                    realized=cases))
        probe.cache_clear()
    return dict(metadata=digest, transport=transport, records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    report = dict(controls=controls(), gemm=gemm(), convolution=convolution())
    args.output.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(report, sort_keys=True, allow_nan=False).encode()
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(report["controls"], "literal controls,", len(report["gemm"]["records"]), "GEMM and",
          len(report["convolution"]["records"]), "convolution transport profiles.")


if __name__ == "__main__":
    main()
