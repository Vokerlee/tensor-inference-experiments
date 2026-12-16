"""Audit operand bytes, ownership intervals and periodic buffer constraints."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
import json
from pathlib import Path

from audit_conv_lend_link_slots import check_storage, replay
from audit_conv_lend_period_witness import check
from audit_conv_receiver_schedule import verify_bound
from conv_prepared_residency import cases, compiled, settings


def by_kind(program, begin, end):
    selected = defaultdict(list)
    for i in range(begin, end):
        selected[program.events[i].kind].append(i)
    return selected


def audit_structure(p, record, setup, spec, study, masks):
    assert masks == record["masks"]
    n = setup["channels"]
    traffic = dict(raw=16*n, prepared=12*n*2, wide_read=256, narrow_read=2*n)
    assert record["traffic"] == traffic
    assert len(p.input_leases) == len(p.prepared_leases) == spec["tile_count"]
    for i, (writer, raw_end) in enumerate(p.input_leases):
        prepared_begin, prepared_end = p.prepared_leases[i]
        begin, end = p.tile_boundaries[i:i + 2]
        nodes = by_kind(p, begin, end)
        assert [writer] == nodes["read"] and [prepared_begin] == nodes["transform"]
        assert prepared_end == nodes["matrix"][-1]
        write, = nodes["prepared_write"]
        assert (prepared_begin, 0) in p.events[write].parents
        assert p.events[write].duration == (traffic["prepared"] + setup["port"] - 1) // setup["port"]
        assert raw_end == (write if setup["release"] == "split" else prepared_end)
        if i >= setup["raw_slots"]:
            assert (p.input_leases[i - setup["raw_slots"]][1], 0) in p.events[writer].parents
        if i >= setup["prepared_slots"]:
            assert (p.prepared_leases[i - setup["prepared_slots"]][1], 0) in p.events[prepared_begin].parents
        chosen = masks[i % len(masks)]
        expected_wide = 2 * (12 - len(chosen))
        assert len(nodes["prepared_read_wide"]) == expected_wide
        assert len(nodes["prepared_read_narrow"]) == len(chosen)
        assert len(nodes["matrix"]) == len(nodes["F"]) == expected_wide + len(chosen)
        assert len(nodes["cast_launch"]) == len(nodes["cast_commit"]) == len(chosen)
        assert len(nodes["R"]) == 4 and len(p.faces[i]) == 2
        meta = write
        if record["late"]:
            meta, = nodes["observe"]
            assert p.events[meta].duration == record["late"] and (write, 0) in p.events[meta].parents
        else:
            assert not nodes["observe"]
        for read in nodes["prepared_read_narrow"]:
            assert p.events[read].duration == (traffic["narrow_read"] + setup["port"] - 1) // setup["port"]
            assert (meta, 0) in p.events[read].parents
        for read in nodes["prepared_read_wide"]:
            assert p.events[read].duration == (traffic["wide_read"] + setup["port"] - 1) // setup["port"]
            gates = [node for node, _ in p.events[read].parents if p.events[node].kind == "reserve"]
            assert len(gates) == 1 and (meta, 0) in p.events[gates[0]].parents
        for read, launch in zip(nodes["prepared_read_narrow"], nodes["cast_launch"], strict=True):
            assert (read, 0) in p.events[launch].parents
        for m in masks[i % len(masks)]:
            assert 0 <= m < 16 and m % 4 != 1
    assert study["channels"] == 256


def peak_storage(program, timeline, setup, traffic):
    ledger = defaultdict(lambda: [0, 0])
    independent = (program.input_leases, program.prepared_leases)
    for j, leases in enumerate(independent):
        for begin, end in leases:
            start = timeline[begin] - program.events[begin].duration
            assert start <= timeline[end]
            ledger[start][j] += 1
            ledger[timeline[end]][j] -= 1
    sizes = [traffic["raw"], traffic["prepared"]]
    live = [0, 0]
    peak = [0, 0]
    combined_peak = 0
    limits = [setup["raw_slots"], setup["prepared_slots"]]
    for when in sorted(ledger):
        for j, delta in enumerate(ledger[when]):
            live[j] += delta
            assert 0 <= live[j] <= limits[j]
            peak[j] = max(peak[j], live[j])
        combined_peak = max(combined_peak, sum(a * b for a, b in zip(live, sizes, strict=True)))
    assert not any(live)
    return dict(raw_slots=peak[0], prepared_slots=peak[1], combined_peak_bytes=combined_peak,
                reserved_bytes=sum(a * b for a, b in zip(limits, sizes, strict=True)))


def compare_bounds(trial, reference):
    t0, t1 = trial
    r0, r1 = reference
    if t1 is not None and Fraction(*t1) < Fraction(*r0):
        return "faster"
    if r1 is not None and Fraction(*r1) < Fraction(*t0):
        return "slower"
    if t0 == t1 == r0 == r1:
        return "equal"
    return "unresolved"


def summary(records, previous):
    groups, tallies, detail = defaultdict(dict), Counter(), []
    baselines = {tuple(row["setup"]["cohort"]): row for row in previous}
    for record in records:
        setup, rel, policy = record["setup"], record["setup"]["release"], record["setup"]["policy"]
        cohort = tuple(setup["cohort"])
        key = (cohort, setup["raw_slots"], setup["prepared_slots"], setup["port"])
        for calendar, item in record["schedules"].items():
            group = groups[key, calendar]
            group[rel, policy] = [item["lower"], item["upper"]]
            against_direct = compare_bounds(group[rel, policy], baselines[cohort]["comparisons"]["direct"][calendar])
            tallies[f"{rel}/{policy}/vs_direct/{against_direct}"] += 1
    for (_, calendar), group in groups.items():
        for rel, policy in group:
            variant = group[rel, policy]
            if rel == "split":
                value = compare_bounds(variant, group["coupled", policy])
                tallies[f"split/{policy}/vs_coupled/{value}"] += 1
            if policy != "wide":
                value = compare_bounds(variant, group[rel, "wide"])
                tallies[f"{rel}/{policy}/vs_wide/{value}"] += 1
    for case in records:
        detail.append(dict(setup=case["setup"], late=case["late"],
                           narrow_counts=list(map(len, case["masks"])), cycle_labels=case["cycle"]["cycle_leases"],
                           intervals={cal: [row["lower"], row["upper"]] for cal, row in case["schedules"].items()},
                           storage=case["storage"]))
    return tallies, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    arg = parser.parse_args()
    saved = json.loads(gzip.decompress((arg.directory / "summary.json.gz").read_bytes()))
    study, dispatch, guard, spec, link, rate, groups, controls, baselines = cases()
    edges = schedules = 0
    for (setup, group, allowed, quota), record in zip(settings(study, rate, groups, controls), saved["cases"], strict=True):
        assert json.loads(json.dumps(setup)) == record["setup"]
        p, masks, late, traffic = compiled(setup, group, allowed, quota, study, dispatch, guard, spec, link)
        assert record["late"] == late and record["traffic"] == traffic
        audit_structure(p, record, setup, spec, study, masks)
        lower, count = verify_bound(p, record["cycle"], spec)
        edges += count
        record["storage"] = {}
        for calendar, observed in record["schedules"].items():
            assert Fraction(*observed["lower"]) == lower
            time, _, _ = replay(p, calendar, spec["token_ticks"], True)
            assert time[p.faces[-1][-1]] == observed["final"]
            check_storage(p, time, setup["result_bytes"], setup["raw_slots"])
            record["storage"][calendar] = peak_storage(p, time, setup, traffic)
            witness = observed["witness"]
            if witness is not None:
                check(p, witness, spec, calendar)
                assert lower <= Fraction(*observed["upper"]) == Fraction(witness["period"], witness["patterns"])
                schedules += 1
            else:
                assert observed["upper"] is None
    comparisons, detail = summary(saved["cases"], baselines)
    report = dict(graphs=len(detail), schedules=schedules, edges=edges, comparisons=comparisons, details=detail)
    (arg.directory / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: report[key] for key in ("graphs", "schedules", "edges")}), flush=True)


if __name__ == "__main__":
    main()
