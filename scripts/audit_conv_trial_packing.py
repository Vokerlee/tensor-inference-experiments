"""Price per-plane trial packing with exact wide fallback and finite credits."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from itertools import product
import json
from pathlib import Path

from audit_conv_causal_width import classify, verify_capture, verify_decisions
from audit_conv_lend_link_slots import check_storage, replay
from audit_conv_lend_period_witness import check
from audit_conv_receiver_schedule import verify_bound
from conv_causal_width import capture_data, cases, compiled, make_pattern
from conv_credit_cycle_bound import encode, solve
from conv_fused_contrast import READOUTS, emit_contrast, live_planes
from conv_lend_link_slots import evaluate
from conv_lend_period_witness import find
from conv_link_event_program import Program, TrialPacking, WinogradTail, compile_tile
from conv_supported_release_service import plane_order


LIVE = tuple(plane for plane in plane_order("site_first") if plane in live_planes(READOUTS["horizontal"]))
PREFIXES = (3, 6, 9, 12)
FLAG_TICKS = (0, 1, 2, 4)
CHANNELS = (192, 256)


def proposal(group, setup, study, link, spec, prefix, flag_ticks, pack_first, packed_slots):
    eligible = set(LIVE[:prefix])
    trial = TrialPacking(prefix, flag_ticks, pack_first, packed_slots)
    tail = WinogradTail(LIVE, 14, 2, emit_contrast)
    masks = [sorted(plane for plane in eligible if row["planes"][str(plane)]["peak"] <= study["int8_limit"])
             for row in group]
    # The prefix is fixed before data. The masks instantiate only the
    # suffix of each plane's event graph after its overflow result.
    pattern, _ = make_pattern(dict(setup, policy="peak"), group, study, masks)
    program = Program()
    for tile in range(spec["tile_count"]):
        compile_tile(program, pattern[tile % len(pattern)], setup["mode"],
                     study["result_bytes"] // 512, setup["rate"], link,
                     winograd_tail=tail, trial_packing=trial)
        program.tile_boundaries.append(len(program.events))
    return program, masks


def audit_attempts(program, masks, group, setup, prefix, flag_ticks, study, pack_first, packed_slots):
    checks = Counter()
    latency, interval, slots, *_ = setup["rate"]
    previous_launch = previous_flag = None
    commits = []
    packed_history = []
    for tile, (start, stop) in enumerate(zip(program.tile_boundaries, program.tile_boundaries[1:])):
        record = group[tile % len(group)]
        narrow = masks[tile % len(group)]
        stages = program.events[start:stop]
        transform, = [i for i in range(start, stop) if program.events[i].kind == "transform"]
        assert not any(event.kind in ("observe", "observe_source") for event in stages)
        assert Counter(event.kind for event in stages)["matrix"] == 2 * len(LIVE) - len(narrow)
        cursor = 0
        for position, plane in enumerate(LIVE):
            entries = []
            while cursor < len(stages):
                index = start + cursor
                event = stages[cursor]
                cursor += 1
                entries.append((index, event))
                if event.kind == "local_plane" or (
                    event.kind == "R" and len([1 for _, item in entries if item.kind == "R"]) == 2
                ):
                    break
            trial = position < prefix
            launches = [(i, e) for i, e in entries if e.kind == "cast_launch"]
            flags = [(i, e) for i, e in entries if e.kind == "pack_flag"]
            feeds = [(i, e) for i, e in entries if e.kind == "input_ready"]
            conversion = trial and (pack_first or plane in narrow)
            assert len(flags) == int(trial) and len(launches) == int(conversion)
            assert len(feeds) == (1 if plane in narrow else 2)
            bounds = record["planes"][str(plane)]
            assert (plane in narrow) == (trial and bounds["peak"] <= study["int8_limit"])
            if plane not in narrow:
                assert bounds["bf16_exact"]
            if not trial:
                continue
            flag, done = flags[0]
            flag_predecessors = set() if previous_flag is None else {(previous_flag, 0)}
            assert done.duration == flag_ticks
            if not pack_first:
                assert set(done.parents) == flag_predecessors | {(transform, 0)}
                assert all((flag, 0) in event.parents for _, event in feeds)
            previous_flag = flag
            checks["trials"] += 1
            checks["promotions"] += plane in narrow
            checks["rejections"] += plane not in narrow
            checks["conversions"] += conversion
            if not conversion:
                continue
            launch, request = launches[0]
            committed, commit = next((idx, item) for idx, item in entries if item.kind == "cast_commit")
            ready = transform if pack_first else flag
            expected = {(ready, 0)}
            if previous_launch is not None:
                expected.add((previous_launch, interval))
            if len(commits) >= slots:
                expected.add((commits[-slots], 0))
            assert set(request.parents) == expected
            if pack_first:
                assert set(done.parents) == flag_predecessors | {(launch, latency)}
                assert (flag, 0) in commit.parents
            else:
                assert (launch, latency) in commit.parents
            assert all((committed, 0) in event.parents for _, event in feeds)
            if packed_slots:
                # Validate the exact credit predecessor and which operation
                # consumes each committed packed vector.
                parents = set() if not commits else {(commits[-1], 0)}
                if len(packed_history) >= packed_slots:
                    parents.add((packed_history[-packed_slots][1], 0))
                parents.add((flag, 0) if pack_first else (launch, latency))
                assert set(commit.parents) == parents
                first_feed = next(i for i, event in entries if event.kind == "F")
                packed_history.append((committed, first_feed if plane in narrow else committed))
            previous_launch = launch
            commits.append(committed)
    assert packed_history == program.packed_leases
    return checks


def certificate(program, spec, link, study, slots, packed_slots=0, trace_audit=None):
    ticks = spec["token_ticks"]
    cycle = solve(program, spec["tiles_per_input_pattern"], ticks)
    lower, edges = verify_bound(program, cycle, spec)
    results, counters = {}, Counter(dependencies=edges)
    for calendar in spec["calendars"]:
        ends, _, _ = evaluate(program, calendar, ticks, lending=True)
        other, _, _ = replay(program, calendar, ticks, True)
        assert list(ends) == list(other)
        check_storage(program, other, study["result_bytes"], link["raw_slots"])
        # The in-flight trial owns a converter slot until commit,
        # independent of whether the result will be used or discarded.
        inflight = Counter()
        launches = [i for i, event in enumerate(program.events) if event.kind == "cast_launch"]
        for a, b in zip(launches, program.staged, strict=True):
            assert ends[a] <= ends[b]
            inflight[ends[a]] += 1
            inflight[ends[b]] -= 1
        used = high = 0
        for stamp in sorted(inflight):
            used += inflight[stamp]
            high = max(high, used)
        assert 0 <= high <= slots and used == 0
        packed_live = Counter()
        for start, end in program.packed_leases:
            assert ends[start] <= ends[end]
            packed_live[ends[start]] += 1
            packed_live[ends[end]] -= 1
        packed, packed_peak = 0, 0
        for stamp in sorted(packed_live):
            packed += packed_live[stamp]
            packed_peak = max(packed_peak, packed)
        assert packed == 0 and packed_peak <= packed_slots
        witness = find(program, ends, spec, calendar)
        upper = Fraction(witness["period"], witness["patterns"]) if witness is not None else None
        if witness is not None:
            check(program, witness, spec, calendar)
            assert upper >= lower
            counters["periods"] += 1
        extra = {} if trace_audit is None else trace_audit(other)
        results[calendar] = dict(**extra, lower=encode(lower), upper=None if upper is None else encode(upper),
                                 first=ends[program.faces[0][0]], last=ends[program.faces[-1][-1]],
                                 cast_peak=high, packed_peak=packed_peak, witness=witness)
    return dict(cycle=cycle, schedules=results), counters


def controls(group, setup, study, link, spec, prefix, price, side, packed_slots=0):
    pack_first = side == "pack-first"
    program, masks = proposal(group, setup, study, link, spec, prefix, price, pack_first, packed_slots)
    audit = audit_attempts(program, masks, group, setup, prefix, price, study, pack_first, packed_slots)
    outcome, proof = certificate(program, spec, link, study, setup["rate"][2], packed_slots)
    return (dict(prefix=prefix, flag_ticks=price, side=side, packed_slots=packed_slots, masks=masks,
                 **outcome, audit=audit), audit + proof)


def baseline(group, setup, study, link, spec, mode, guard):
    choice = dict(setup, mode=mode, policy=guard)
    program, masks, cost = compiled(choice, group, spec, link, study)
    verify_decisions(program, masks, dict(setup=choice, masks=masks, costs=list(cost)), group, spec, study, cost)
    outcome, proof = certificate(program, spec, link, study, choice["rate"][2])
    return dict(masks=masks, costs=cost, **outcome), proof


def sweep(study, spec, link, rates, groups):
    counts, records = Counter(), []
    for (cohort, channels), group in groups.items():
        for rate_id, mode in product(study["rate_ids"], study["placements"]):
            setup = dict(cohort=cohort, channels=channels, rate=rates[rate_id], rate_id=rate_id,
                         mode=mode, result_bytes=study["result_bytes"])
            baselines = {}
            for name in ("direct", "wide", "raw32", "peak"):
                base_mode, guard = ("direct", "encoded") if name == "direct" else (mode, name)
                control, tot = baseline(group, setup, study, link, spec, base_mode, guard)
                baselines[name] = control
                counts.update(tot)
            cases_at_setup = []
            for prefix, price, side in product(PREFIXES, FLAG_TICKS, ("pack-first", "guard-first")):
                case, tot = controls(group, setup, study, link, spec, prefix, price, side)
                counts.update(tot)
                if prefix == len(LIVE):
                    assert case["masks"] == baselines["peak"]["masks"]
                cases_at_setup.append(case)
                for calendar, result in case["schedules"].items():
                    for name, reference in baselines.items():
                        decision = classify(result, reference["schedules"][calendar])
                        counts[f"{channels}/{rate_id}/{side}/{prefix}/{price}/{name}/{decision}"] += 1
            buffered = []
            for price, side, slots in product((0, 1, 4), ("pack-first", "guard-first"), (1, 2)):
                case, tot = controls(group, setup, study, link, spec, len(LIVE), price, side, slots)
                assert case["masks"] == baselines["peak"]["masks"]
                counts.update(tot)
                buffered.append(case)
                for calendar, result in case["schedules"].items():
                    for name, reference in baselines.items():
                        decision = classify(result, reference["schedules"][calendar])
                        counts[f"buffer/{channels}/{rate_id}/{slots}/{side}/{price}/{name}/{decision}"] += 1
            records.append(dict(setup=setup, baselines=baselines, trials=cases_at_setup, buffered=buffered))
            print(f"Verified {cohort=} {channels=} {mode=} {rate_id=}", flush=True)
    return records, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study, model, spec, link, rates, raw, previous = cases()
    groups = {key: group for key, group in capture_data(study, model, raw, previous).items()
              if key[1] in CHANNELS}
    numeric = Counter()
    for (cohort, captures, _), channels in product(raw, CHANNELS):
        for (tile, prior), capture in zip(captures, groups[cohort, channels], strict=True):
            key = tuple(prior["key"]), prior["family"], channels
            verify_capture(capture, tile, previous[key], study, model, numeric)
    records, counts = sweep(study, spec, link, rates, groups)
    report = dict(records=records, counts=counts, numeric=numeric)
    args.output.resolve().relative_to(Path.cwd() / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(
        gzip.compress(json.dumps(report, sort_keys=True, allow_nan=False).encode(), mtime=0)
    )
    print(f"{len(records)} hardware settings and {sum(len(row['trials']) for row in records)} trial programs", flush=True)


if __name__ == "__main__":
    main()
