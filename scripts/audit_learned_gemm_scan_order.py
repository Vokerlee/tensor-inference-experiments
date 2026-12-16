"""Verify equal work, port order, finite leases and repeated rate witnesses."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
import json
from pathlib import Path

from audit_conv_lend_link_slots import check_storage, replay
from audit_conv_lend_period_witness import check
from audit_conv_receiver_schedule import verify_bound
from audit_learned_gemm_operand_placement import order, prepared_storage, structure
from learned_gemm_scan_order import analysis_prefix, program_for, sources, timing


SOURCE = {"read", "scan", "observe"}
RAW_PORT = {"scan", "raw_copy"}


def ownership(program):
    row_nodes = [[] for _ in program.faces]
    raw_owner = {raw: i for i, (raw, _) in enumerate(program.input_leases)}
    scan_owner = {}
    for i, (begin, end) in enumerate(zip(program.tile_boundaries[:-1], program.tile_boundaries[1:], strict=True)):
        for node in range(begin, end):
            event = program.events[node]
            row = i
            if event.kind == "read":
                row = raw_owner[node]
            elif event.kind == "scan":
                raw, = (parent for parent, _ in event.parents if parent in raw_owner)
                row = raw_owner[raw]
                scan_owner[node] = row
            elif event.kind == "observe":
                scan, = (parent for parent, _ in event.parents if parent in scan_owner)
                row = scan_owner[scan]
            row_nodes[row].append(node)
    identities = {}
    for row, nodes in enumerate(row_nodes):
        counts = Counter()
        for node in nodes:
            kind = program.events[node].kind
            identities[node] = row, kind, counts[kind]
            counts[kind] += 1
        assert all(counts[kind] == 1 for kind in SOURCE) and counts["raw_copy"] == 3
    assert len(identities) == len(program.events)
    return row_nodes, identities


def expected_order(choice, count):
    if choice == "rolling":
        yield 0, "scan", 0
    for i in range(count):
        if choice == "serial" or choice == "paired" and i % 2 == 0:
            yield i, "scan", 0
        if choice == "paired" and i % 2 == 0 or choice == "rolling" and i + 1 < count:
            yield i + 1, "scan", 0
        for j in range(3):
            yield i, "raw_copy", j


def without_raw_order(program, identities, choice):
    port = [node for node, event in enumerate(program.events) if event.kind in RAW_PORT]
    assert [identities[node] for node in port] == list(expected_order(choice, len(program.faces)))
    raw_predecessor = dict(zip(port[1:], port[:-1], strict=True))
    signatures = {}
    for node, event in enumerate(program.events):
        parents = set(event.parents)
        if node in raw_predecessor:
            parents.remove((raw_predecessor[node], 0))
        signatures[identities[node]] = event.duration, frozenset((identities[parent], lag) for parent, lag in parents)
    return signatures


def check_order_timeline(p, end, rows, identities):
    peak = 0
    busy_until = 0
    observation_overlap = 0
    observe = {}
    for row, nodes in enumerate(rows):
        guard, = [node for node in nodes if p.events[node].kind == "observe"]
        observe[row] = end[guard] - p.events[guard].duration, end[guard]
    for index, event in enumerate(p.events):
        if event.kind in RAW_PORT:
            start = end[index] - event.duration
            assert busy_until <= start
            busy_until = end[index]
            if event.kind == "scan":
                row = identities[index][0]
                if row:
                    prior_start, prior_stop = observe[row - 1]
                    overlap = max(0, min(end[index], prior_stop) - max(start, prior_start))
                    observation_overlap += overlap
                    peak = max(peak, overlap)
    return {"total_scan_overlap_ticks": observation_overlap, "peak_scan_overlap_ticks": peak}


def audit_case(p, row, spec, study, masks, record, reference):
    setup = row["setup"]
    choice = record["order"]
    assert setup == record["setup"] and masks == record["masks"]
    rows, identities = ownership(p)
    signatures = without_raw_order(p, identities, choice)
    assert reference is None or signatures == reference
    traffic = Counter()
    for i, nodes in enumerate(rows):
        ledger = structure(p, setup, masks[i % len(masks)], spec, i, nodes)
        if i < len(masks):
            traffic.update(ledger)
    assert traffic == row["traffic"]
    base, live = timing(spec, study)
    lower, edges = verify_bound(analysis_prefix(p, base), record["cycle"], base)
    if choice == "serial":
        assert Fraction(*row["lower"]) == lower
    totals = Counter(graphs=1, edges=edges)
    schedules = {}
    assert set(record["schedules"]) == set(live["calendars"])
    for calendar, item in record["schedules"].items():
        end, _, _ = replay(p, calendar, live["token_ticks"], True)
        assert end[p.faces[-1][-1]] == item["final"]
        check_storage(p, end, spec["service"]["receiver_slots"] * 512, setup["raw_slots"])
        physical_peak = prepared_storage(p, end, setup["prepared_slots"])
        overlap = check_order_timeline(p, end, rows, identities)
        upper = item["upper"]
        witness = item["witness"]
        if witness is not None:
            check(p, witness, live, calendar)
            assert Fraction(*upper) == Fraction(witness["period"], witness["patterns"]) >= lower
            totals["schedules"] += 1
        else:
            assert upper is None
        if choice == "serial":
            prior_upper = row["schedules"][calendar]["upper"]
            if prior_upper is not None and Fraction(*prior_upper) == lower:
                assert upper == prior_upper
        schedules[calendar] = {"upper": upper, "prepared_peak": physical_peak, **overlap}
    return dict(setup=setup, order=choice, masks=masks, traffic=traffic,
                lower=[lower.numerator, lower.denominator], schedules=schedules), totals, signatures


def best_in_menu(rows, calendar):
    bound = min(Fraction(*row["lower"]) for row in rows)
    witnesses = [Fraction(*upper) for row in rows if (upper := row["schedules"][calendar]["upper"]) is not None]
    best = min(witnesses, default=None)
    return dict(lower=[bound.numerator, bound.denominator],
                schedules={calendar: {"upper": None if best is None else [best.numerator, best.denominator]}})


def compare(rows, prior, policies):
    indexed = {}
    for row in rows:
        s = row["setup"]
        indexed[s["cohort"], s["port"], s["observer"], s["mode"], row["order"]] = row
    wide = {(s["cohort"], s["port"]): row for row in prior if (s := row["setup"])["mode"] == "wide"}
    tallies = Counter()
    comparisons = []
    for key, serial in indexed.items():
        cohort, port, obs, mode, choice = key
        if choice != "serial":
            continue
        peers = {policy: indexed[cohort, port, obs, mode, policy] for policy in policies}
        for calendar in serial["schedules"]:
            for policy in policies:
                if policy != "serial":
                    label = f"{mode}/{policy}_vs_serial/" + order(peers[policy], serial, calendar)
                    tallies[label] += 1
            if mode != "early":
                continue
            alt = {policy: indexed[cohort, port, obs, "late", policy] for policy in policies}
            result = {}
            for policy in policies:
                result[policy] = order(peers[policy], alt[policy], calendar)
                tallies["early_vs_late/" + policy + "/" + result[policy]] += 1
            ea, la = (best_in_menu(family.values(), calendar) for family in (peers, alt))
            result["menu"] = order(ea, la, calendar)
            tallies["early_vs_late/menu/" + result["menu"]] += 1
            tallies["early_menu_vs_wide/" + order(ea, wide[cohort, port], calendar)] += 1
            tallies["late_menu_vs_wide/" + order(la, wide[cohort, port], calendar)] += 1
            comparisons.append(dict(cohort=cohort, port=port, observer=obs, calendar=calendar,
                                    result=result, early_menu=ea, late_menu=la))
    return comparisons, tallies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    stored = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))
    study, spec, prior = sources()
    cases = iter(stored["cases"])
    outcomes = []
    totals = Counter()
    for row in prior:
        setup = row["setup"]
        if setup["mode"] == "wide":
            continue
        reference = None
        for choice in study["orders"]:
            record = next(cases)
            assert choice == record["order"]
            program = program_for(setup, row["masks"], spec, choice)
            audited, stats, signatures = audit_case(program, row, spec, study, row["masks"], record, reference)
            if choice == "serial":
                reference = signatures
            outcomes.append(audited)
            totals.update(stats)
        assert reference is not None
    assert next(cases, None) is None
    comparisons, counts = compare(outcomes, prior, study["orders"])
    report = dict(**totals, outcomes=counts, details=outcomes, comparisons=comparisons)
    (target / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(dict(**totals, outcomes=counts), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
