"""Price source reads on matched Winograd guard and packing schedules."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from itertools import product
import json
from pathlib import Path

from audit_conv_causal_width import classify, verify_capture
from audit_conv_trial_packing import LIVE, baseline, certificate
from conv_causal_width import capture_data, cases, make_pattern
from conv_fused_contrast import emit_contrast
from conv_link_event_program import PreparedPlanePort, Program, TrialPacking, WinogradTail, compile_tile


BANDWIDTHS = (64, 128, 256)
CHANNELS = (192, 256)
MODES = ("wide", "guard-first", "pack-first", "producer-flag")


def occupancy(program, ends, leases, capacity, start_at_launch):
    events = Counter()
    for start, release in leases:
        first = ends[start] - (program.events[start].duration if start_at_launch else 0)
        assert first <= ends[release]
        events[first] += 1
        events[ends[release]] -= 1
    used = peak = 0
    for stamp in sorted(events):
        used += events[stamp]
        assert 0 <= used <= capacity
        peak = max(peak, used)
    assert used == 0
    return peak


def port_trace(program, ends, port):
    read_kinds = {"plane_read_guard", "plane_read_cast", "plane_read_wide"}
    read, write = [], []
    for index, event in enumerate(program.events):
        if event.kind in read_kinds:
            read.append((ends[index] - event.duration, ends[index]))
        elif event.kind == "plane_write":
            (read if port.shared_writes else write).append((ends[index] - event.duration, ends[index]))
    for spans in (read, write):
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    return dict(prepared_peak=occupancy(program, ends, program.prepared_leases, port.tile_slots, True),
                raw_forward_peak=occupancy(program, ends, program.retained_leases, port.retained_slots, True),
                wide_forward_peak=occupancy(program, ends, program.wide_feed_leases, 1, True))


def audit_program(program, modes, port, policy):
    """Check traffic and read readiness for every tile independently of cycles."""
    totals = Counter()
    retained = port.retained_slots > 0
    for tile, (start, stop) in enumerate(zip(program.tile_boundaries, program.tile_boundaries[1:])):
        admitted = modes[tile % len(modes)]
        expected = Counter()
        for plane in LIVE:
            narrow = plane in admitted
            check_read = policy == "guard-first"
            cast_read = policy == "pack-first" or (narrow and not retained)
            wide_read = not narrow and (policy == "wide" or not retained)
            expected["plane_read_guard"] += check_read
            expected["plane_read_cast"] += cast_read
            expected["plane_read_wide"] += wide_read
        actual = Counter(event.kind for event in program.events[start:stop])
        for kind, count in expected.items():
            assert actual[kind] == count, (tile, policy, port, kind, actual[kind], count)
        assert actual["plane_write"] == 1
        assert actual["matrix"] == 2 * len(LIVE) - len(admitted)
        assert actual["pack_flag"] == (0 if policy == "wide" else len(LIVE))
        if policy == "producer-flag":
            writer, = [index for index in range(start, stop) if program.events[index].kind == "plane_write"]
            assert all((writer, 0) in event.parents for event in program.events[start:stop] if event.kind == "pack_flag")
        totals.update(expected)
        totals["matrix"] += actual["matrix"]
        totals["plane_write"] += actual["plane_write"]

    kinds = {"plane_read_guard", "plane_read_cast", "plane_read_wide"}
    last_read = last_write = None
    for index, event in enumerate(program.events):
        if event.kind in kinds or (event.kind == "plane_write" and port.shared_writes):
            assert last_read is None or (last_read, 0) in event.parents
            last_read = index
        if event.kind == "plane_write" and not port.shared_writes:
            assert last_write is None or (last_write, 0) in event.parents
            last_write = index

    assert len(program.prepared_leases) == len(program.tile_boundaries) - 1
    expected_retained = (len(program.tile_boundaries)-1)*len(LIVE) if retained and policy != "wide" else 0
    assert len(program.retained_leases) == expected_retained
    return totals


def program_for(group, setup, study, link, spec, port, policy):
    mask = [sorted(int(plane) for plane, record in tile["planes"].items()
                   if policy != "wide" and record["peak"] <= study["int8_limit"]) for tile in group]
    pattern, _ = make_pattern(dict(setup, policy="peak"), group, study, mask)
    tail = WinogradTail(LIVE, 14, 2, emit_contrast)
    pack = TrialPacking(prefix=0 if policy == "wide" else len(LIVE), flag_ticks=1,
                        pack_first=policy == "pack-first", output_slots=1,
                        port=port, producer_flag=policy == "producer-flag")
    program = Program()
    for tile in range(spec["tile_count"]):
        compile_tile(program, pattern[tile % len(pattern)], setup["mode"],
                     study["result_bytes"] // 512, setup["rate"], link, winograd_tail=tail,
                     trial_packing=pack)
        program.tile_boundaries.append(len(program.events))
    return program, mask


def work_floor(mask, port, policy, converter_latency, token_ticks):
    n = len(LIVE)
    attempted = len(mask) * n if policy != "wide" else 0
    accepted = sum(map(len, mask))
    reads = len(mask) * n
    if not port.retained_slots and policy == "guard-first":
        reads += attempted
    if not port.retained_slots and policy == "pack-first":
        reads += attempted - accepted
    read_ticks = reads * port.ticks()
    write_ticks = len(mask) * port.ticks(n)
    total = read_ticks + write_ticks if port.shared_writes else max(read_ticks, write_ticks)
    lease = Fraction()
    if port.retained_slots:
        # Every trial holds a full wide register from the start of its
        # read until launch (guard first) or the flag (pack first).
        # Rejection holds the same register for both K128 transfers.
        durations = port.ticks() + 1 + (converter_latency if policy == "pack-first" else 0)
        lease = Fraction(attempted * durations + (attempted - accepted) * 2 * token_ticks,
                         port.retained_slots)
    return dict(read_planes=reads, write_planes=len(mask) * n, accepted=accepted,
                read_bytes=reads * port.plane_bytes, write_bytes=len(mask) * n * port.plane_bytes,
                port_floor=total, retained_floor=[lease.numerator, lease.denominator])


def sweep(study, spec, link, rates, groups):
    counted, records = Counter(), []
    for (cohort, channels), group in groups.items():
        for rate_id, placement in product(study["rate_ids"], study["placements"]):
            setup = dict(cohort=cohort, channels=channels, rate=rates[rate_id], rate_id=rate_id,
                         mode=placement, result_bytes=study["result_bytes"])
            direct, counts = baseline(group, setup, study, link, spec, "direct", "encoded")
            counted.update(counts)
            rows = []
            for price, shared in product(BANDWIDTHS, (False, True)):
                for policy in MODES:
                    slots = (0, 1, 2, 3) if channels == 256 else (0, 1)
                    for keep in slots if policy in ("guard-first", "pack-first") else (0,):
                        port = PreparedPlanePort(2 * channels, price, 2, keep, shared)
                        program, mask = program_for(group, setup, study, link, spec, port, policy)
                        events = audit_program(program, mask, port, policy)
                        service, proof = certificate(program, spec, link, study, setup["rate"][2], 1,
                                                     lambda ends: port_trace(program, ends, port))
                        floor = work_floor(mask, port, policy, setup["rate"][0], spec["token_ticks"])
                        checked_reads = sum(events[kind] for kind in ("plane_read_guard", "plane_read_cast",
                                                                     "plane_read_wide"))
                        assert checked_reads*len(mask) == floor["read_planes"]*spec["tile_count"]
                        for cal, result in service["schedules"].items():
                            assert Fraction(*result["lower"]) >= max(floor["port_floor"],
                                                                     Fraction(*floor["retained_floor"]))
                            decision = classify(result, direct["schedules"][cal])
                            counted[f"{channels}/{rate_id}/{price}/{shared}/{policy}/{keep}/{decision}"] += 1
                        counted.update(proof)
                        rows.append(dict(bytes_per_tick=price, shared_writes=shared, policy=policy,
                                         retained_slots=keep, masks=mask, floor=floor,
                                         events=events, **service))
            records.append(dict(setup=setup, direct=direct, variants=rows))
            print(f"Verified {cohort=} {channels=} {placement=} {rate_id=}", flush=True)
    return records, counted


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
    print(f"{len(records)} hardware settings and {sum(len(row['variants']) for row in records)} port programs", flush=True)


if __name__ == "__main__":
    main()
