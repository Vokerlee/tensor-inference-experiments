"""Verify convolution rate comparisons and bounds across unsampled rates."""

import argparse
from collections import Counter
from copy import copy
from fractions import Fraction
import gzip
import json
from pathlib import Path

from audit_conv_lend_link_slots import check_storage, replay
from audit_conv_lend_period_witness import check, periodic_input
from audit_conv_prepared_residency import audit_structure, peak_storage
from audit_conv_receiver_schedule import verify_bound
from conv_link_event_program import Event
from conv_matrix_rate import controls


def independent_program(base, scale, duration):
    p = copy(base)
    p.events = []
    for kind, ticks, parents in ((event.kind, event.duration, event.parents) for event in base.events):
        fixed_time = 0 if kind == "matrix" else ticks * scale
        matrix_time = duration if kind == "matrix" else 0
        scaled_lags = tuple((index, scale * lag) for index, lag in parents)
        p.events.append(Event(kind, fixed_time + matrix_time, scaled_lags))
    return p


def check_direct(p, setup, spec):
    blocks = -(-12 * setup["channels"] // 256)
    assert not p.prepared_leases
    for i, face in enumerate(p.faces):
        first, end = p.tile_boundaries[i:i + 2]
        counts = Counter(event.kind for event in p.events[first:end])
        assert counts["F"] == counts["matrix"] == 2 * blocks
        assert counts["R"] == 4 and len(face) == 2
        assert counts["read"] == 1 and counts["cast_launch"] == counts["observe"] == 0
    assert len(p.faces) == spec["tile_count"]


def inspect_cycle(p, bound, spec, matrix):
    n = spec["tiles_per_input_pattern"]
    window = periodic_input(p, spec["tile_count"], n)
    cycle = bound["cycle"]
    scalable = sum(window[src][0] == "matrix" for src, _, _, _ in cycle)
    fixed = sum(gap for _, _, gap, _ in cycle) - matrix * scalable
    advance = sum(delay for _, _, _, delay in cycle)
    assert fixed >= 0 and advance > 0
    all_work = Counter()
    for kind, duration, _ in window:
        if kind in ("F", "R"):
            all_work["link"] += spec["token_ticks"]
        else:
            server = {"prepared_write": "transform", "prepared_read_wide": "prepared_read",
                      "prepared_read_narrow": "prepared_read"}.get(kind, kind)
            all_work[server] += duration
    return [fixed, scalable, advance], max(all_work.values()), all_work["matrix"] // matrix


def audit_case(base, setup, record, spec, timed, settings):
    scale = settings["ticks_per_base_tick"]
    direct = setup["mode"] == "direct"
    if direct:
        check_direct(base, setup, spec)
    else:
        audit_structure(base, record, setup, spec, {"channels": setup["channels"]}, record["masks"])
    reserved = setup["raw_slots"] * record["traffic"]["raw"]
    if not direct:
        reserved += setup["prepared_slots"] * record["traffic"]["prepared"]
    assert reserved == settings["operand_budget_bytes"]
    rows = []
    totals = Counter()
    for matrix, sample in zip(settings["matrix_issue_ticks"], record["samples"], strict=True):
        assert matrix == sample["matrix"]
        p = independent_program(base, scale, matrix)
        bound = sample["cycle"]
        lower, edges = verify_bound(p, bound, timed)
        totals.update(graphs=1, edges=edges)
        line, work, issues = inspect_cycle(p, bound, timed, matrix)
        assert work <= lower
        assert work >= bound["shared_work"]
        schedules = {}
        assert set(sample["schedules"]) == set(timed["calendars"])
        for calendar, result in sample["schedules"].items():
            end, _, _ = replay(p, calendar, timed["token_ticks"], True)
            assert end[p.faces[-1][-1]] == result["final"]
            check_storage(p, end, setup["result_bytes"], setup["raw_slots"])
            if not direct:
                peak_storage(p, end, setup, record["traffic"])
            witness = result["witness"]
            upper = result["upper"]
            if witness is not None:
                check(p, witness, timed, calendar)
                assert lower <= Fraction(*upper) == Fraction(witness["period"], witness["patterns"])
                totals["schedules"] += 1
            else:
                assert upper is None
            schedules[calendar] = upper
        rows.append(dict(matrix=matrix, lower=[lower.numerator, lower.denominator], schedules=schedules,
                         cycle_line=line, critical=bound["cycle_leases"], work=work, matrix_issues=issues))
    for row in rows:
        for a, b, delta in (point["cycle_line"] for point in rows):
            assert Fraction(a + b * row["matrix"], delta) <= Fraction(*row["lower"])
    return dict(setup=setup, samples=rows, selected=list(map(len, record["masks"]))), totals


def winner(direct_witness, winograd_witness, direct_bound, winograd_bound):
    if direct_witness is not None and Fraction(*direct_witness) < winograd_bound:
        return "direct"
    if winograd_witness is not None and Fraction(*winograd_witness) < direct_bound:
        return "winograd"
    if (direct_witness is not None and winograd_witness is not None
            and Fraction(*direct_witness) == Fraction(*winograd_witness) == direct_bound == winograd_bound):
        return "equal"
    return "unresolved"


def compare(rows):
    direct = {tuple(row["setup"]["cohort"]): row for row in rows if row["setup"]["mode"] == "direct"}
    tallies = Counter()
    comparisons = []
    for row in rows:
        setup = row["setup"]
        if setup["mode"] == "direct":
            continue
        a = direct[tuple(setup["cohort"])]["samples"]
        b = row["samples"]
        for calendar in a[0]["schedules"]:
            points, segments = [], []
            for d, w in zip(a, b, strict=True):
                db, wb = Fraction(*d["lower"]), Fraction(*w["lower"])
                result = winner(d["schedules"][calendar], w["schedules"][calendar], db, wb)
                independent = "direct" if d["work"] < w["work"] else "winograd" if d["work"] > w["work"] else "equal"
                tallies["point/" + result] += 1
                if independent != result:
                    tallies["different_from_work/" + result] += 1
                points.append([d["matrix"], result, independent])
            # A fixed slower-rate schedule is still feasible at a faster
            # rate by padding matrix completion to its original duration.
            for lo, hi, low, high in zip(a[:-1], a[1:], b[:-1], b[1:], strict=True):
                result = winner(hi["schedules"][calendar], high["schedules"][calendar],
                                Fraction(*lo["lower"]), Fraction(*low["lower"]))
                tally = result if result in ("direct", "winograd") else "unresolved"
                tallies["segment/" + tally] += 1
                segments.append([lo["matrix"], hi["matrix"], tally])
            comparisons.append(dict(setup=setup, calendar=calendar, points=points, segments=segments))
    return comparisons, tallies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    directory = parser.parse_args().directory
    saved = json.loads(gzip.decompress((directory / "summary.json.gz").read_bytes()))
    rows = []
    totals = Counter()
    for (setup, base, masks, late, traffic, spec, timed, settings), record in zip(controls(), saved["cases"], strict=True):
        assert record["setup"] == json.loads(json.dumps(setup))
        assert record["masks"] == masks and record["late"] == late and record["traffic"] == traffic
        row, metrics = audit_case(base, setup, record, spec, timed, settings)
        rows.append(row)
        totals.update(metrics)
    comparisons, counts = compare(rows)
    report = dict(**totals, comparisons=comparisons, outcomes=counts, details=rows)
    (directory / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(dict(**totals, outcomes=counts), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
