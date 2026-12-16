"""Verify the frozen RMS admissions, lease causality, traffic and schedules."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
import json
from pathlib import Path

from audit_conv_lend_link_slots import check_storage, replay
from audit_conv_lend_period_witness import check
from audit_conv_receiver_schedule import verify_bound
from audit_learned_column_observer import dot, quantizer
from audit_streamed_rms_receiver import exact_pairs
from learned_gemm_operand_placement import compile_stream, settings, sources


def verify_masks(fixture, spec, cases, saved):
    weight, activations, bias, eps, info = fixture
    numeric = Counter()
    chosen = {}
    k = spec["tolerance_denominator"]
    for row_id, x in zip(info["selected"], activations, strict=True):
        baseline = [dot(line, x) + b for b, line in zip(bias, weight, strict=True)]
        power = dot(baseline, baseline)
        errors = quantizer(x, 8, 256)
        partials = [[dot(chunk, line[a:a + 256]) for line in weight]
                    for a, chunk in zip(range(0, 768, 256), errors, strict=True)]
        passing = [0]
        for mask in range(1, 8):
            bits = [j for j in range(3) if (mask >> j) & 1]
            row = cases[row_id, mask]
            assert row["energies"] == [dot(errors[j], errors[j]) for j in bits]
            delta = [sum(parts[j] for j in bits) for parts in zip(*partials, strict=True)]
            reference = row["reference_lower"]
            upper = row["upper"]["uniform_power"]
            assert 0 <= reference <= power and dot(delta, delta) <= upper
            actual = [a + b for a, b in zip(baseline, delta, strict=True)]
            passes = exact_pairs(baseline, actual, eps, k)
            certify = upper <= Fraction((4 * k*k - 1) * (eps + reference), 4 * k**4)
            numeric["tested_masks"] += 1
            numeric["exact_passes"] += passes
            numeric["certified_masks"] += certify
            if certify:
                assert passes
                passing.append(mask)
        chosen[row_id] = min(passing, key=lambda x: (-x.bit_count(), x))
        numeric[f"rows_with_{chosen[row_id].bit_count()}_narrow"] += 1
    assert list(chosen.items()) == [tuple(pair) for pair in saved]
    return chosen, numeric


def dependency(p, later, earlier):
    assert (earlier, 0) in p.events[later].parents


def timing(p, event, size, port):
    actual = p.events[event].duration
    assert (actual - 1) * port < size <= actual * port


def structure(p, setup, mask, spec, i, identifiers=None):
    if identifiers is None:
        start, stop = p.tile_boundaries[i:i + 2]
        identifiers = range(start, stop)
    events = defaultdict(list)
    for index in identifiers:
        events[p.events[index].kind].append(index)
    raw, = events["read"]
    release, = events["raw_release"]
    reserve, = events["prepared_reserve"]
    reads = events["prepared_read"]
    writes = events["prepared_write"]
    assert p.input_leases[i] == (raw, release)
    assert p.prepared_leases[i] == (reserve, reads[-1])
    assert len(writes) == len(events["raw_copy"]) == 3
    timing(p, raw, 1536, spec["service"]["raw_port"])
    dependency(p, reserve, raw)
    dependency(p, release, writes[-1])
    if i >= setup["raw_slots"]:
        dependency(p, raw, p.input_leases[i - setup["raw_slots"]][1])
    if i >= setup["prepared_slots"]:
        dependency(p, reserve, p.prepared_leases[i - setup["prepared_slots"]][1])
    observed = setup["mode"] != "wide"
    if observed:
        scan, = events["scan"]
        guard, = events["observe"]
        timing(p, scan, 1536, spec["service"]["raw_port"])
        assert p.events[guard].duration == setup["observer"]
        dependency(p, scan, raw)
        dependency(p, guard, scan)
        dependency(p, release, guard)
    else:
        assert not events["scan"] and not events["observe"] and mask == 0

    narrow = mask.bit_count()
    early = setup["mode"] == "early"
    assert len(events["cast_early"]) == (narrow if early else 0)
    assert len(events["cast_late"]) == (narrow if not early else 0)
    assert (len(events["F"]) == len(events["matrix"]) == len(events["accumulate"])
            == len(events["partial_return"]) == 6 - narrow)
    assert len(events["R"]) == 2 and len(events["rms"]) == len(events["normalize"]) == 1
    assert p.faces[i] == (events["R"][-1],)
    dependency(p, events["rms"][0], events["accumulate"][-1])
    dependency(p, events["normalize"][0], events["rms"][0])

    reader = iter(reads)
    caster = iter(events["cast_early"] if early else events["cast_late"])
    written = 0
    for block, (copy, write) in enumerate(zip(events["raw_copy"], writes, strict=True)):
        packed = bool(mask & (1 << block))
        timing(p, copy, 512, spec["service"]["raw_port"])
        dependency(p, copy, reserve)
        if early:
            dependency(p, copy, guard)
        payload = copy
        if early and packed:
            payload = next(caster)
            dependency(p, payload, copy)
        dependency(p, write, payload)
        width = 256 if early and packed else 512
        timing(p, write, width, setup["port"])
        written += width
        for _ in range(1 if packed else 2):
            read = next(reader)
            timing(p, read, width if packed else 256, setup["port"])
            dependency(p, read, write)
            if observed:
                dependency(p, read, guard)
            if packed and not early:
                dependency(p, next(caster), read)
    assert next(reader, None) is None and next(caster, None) is None
    return Counter(operand_ingress_bytes=1536, raw_scan_bytes=1536 * observed, raw_copy_bytes=1536,
                   prepared_write_bytes=written, prepared_read_bytes=written, lhs_bytes=256 * (6 - narrow),
                   partial_return_bytes=512 * (6 - narrow), receiver_output_bytes=512)


def prepared_storage(program, trace, capacity):
    ledger = Counter()
    for start, release in program.prepared_leases:
        assert trace[start] <= trace[release]
        ledger[trace[start]] += 1
        ledger[trace[release]] -= 1
    live = peak = 0
    for stamp in sorted(ledger):
        live += ledger[stamp]
        assert 0 <= live <= capacity
        peak = max(peak, live)
    assert live == 0
    return peak


def audit_case(setup, masks, record, spec):
    assert setup == record["setup"] and masks == record["masks"]
    p = compile_stream(setup, masks, spec)
    timing_spec = spec["replay"]
    tiles = timing_spec["tile_count"]
    assert len(p.input_leases) == len(p.prepared_leases) == tiles
    traffic = Counter()
    for i in range(tiles):
        row = structure(p, setup, masks[i % len(masks)], spec, i)
        if i < len(masks):
            traffic.update(row)
    lower, edges = verify_bound(p, record["cycle"], timing_spec)
    window = p.events[p.tile_boundaries[tiles - len(masks)]:p.tile_boundaries[tiles]]
    critical = sorted({window[node].kind for edge in record["cycle"]["cycle"] for node in edge[:2]})
    totals = Counter(graphs=1, edges=edges)
    certificates = {}
    assert set(record["schedules"]) == set(timing_spec["calendars"])
    for calendar, item in record["schedules"].items():
        end, _, _ = replay(p, calendar, timing_spec["token_ticks"], True)
        assert end[p.faces[-1][-1]] == item["final"]
        check_storage(p, end, spec["service"]["receiver_slots"] * 512, setup["raw_slots"])
        peak = prepared_storage(p, end, setup["prepared_slots"])
        upper = item["upper"]
        if item["witness"] is not None:
            check(p, item["witness"], timing_spec, calendar)
            assert Fraction(*upper) == Fraction(item["witness"]["period"], item["witness"]["patterns"]) >= lower
            totals["schedules"] += 1
        else:
            assert upper is None
        certificates[calendar] = {"upper": upper, "prepared_peak": peak}
    return dict(setup=setup, masks=masks, traffic=traffic, lower=[lower.numerator, lower.denominator],
                critical=critical, schedules=certificates), totals


def order(a, b, calendar):
    au, bu = a["schedules"][calendar]["upper"], b["schedules"][calendar]["upper"]
    if au is not None and Fraction(*au) < Fraction(*b["lower"]):
        return "faster"
    if bu is not None and Fraction(*bu) < Fraction(*a["lower"]):
        return "slower"
    if au == bu == a["lower"] == b["lower"]:
        return "equal"
    return "unresolved"


def compare(rows):
    indexed = {}
    for row in rows:
        s = row["setup"]
        indexed[s["cohort"], s["raw_slots"], s["port"], s["mode"], s["observer"]] = row
    outcomes = Counter()
    for key, early in indexed.items():
        cohort, raw, port, mode, observed = key
        if mode != "early":
            continue
        late = indexed[cohort, raw, port, "late", observed]
        wide = indexed[cohort, raw, port, "wide", 0]
        saved = 256 * sum(mask.bit_count() for mask in early["masks"])
        assert early["masks"] == late["masks"]
        for name in early["traffic"]:
            difference = late["traffic"][name] - early["traffic"][name]
            assert difference == (saved if name.startswith("prepared_") else 0)
        for calendar in early["schedules"]:
            outcomes["early_vs_late/" + order(early, late, calendar)] += 1
            outcomes["early_vs_wide/" + order(early, wide, calendar)] += 1
            outcomes["late_vs_wide/" + order(late, wide, calendar)] += 1
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    stored = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))
    spec, fixture, cases = sources()
    masks, numeric = verify_masks(fixture, spec, cases, stored["masks"])
    rows = []
    totals = Counter()
    for (setup, group), record in zip(settings(spec, masks), stored["cases"], strict=True):
        row, metrics = audit_case(setup, group, record, spec)
        totals.update(metrics)
        rows.append(row)
    report = dict(**totals, numerical=numeric, outcomes=compare(rows), details=rows)
    (target / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "details"}), flush=True)


if __name__ == "__main__":
    main()
