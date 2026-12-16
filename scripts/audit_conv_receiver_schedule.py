"""Audit scheduled precision decisions, receiver leases and period bounds."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
import json
from pathlib import Path

from audit_conv_lend_link_slots import check_storage, replay
from audit_conv_lend_period_witness import check, periodic_input
from conv_receiver_schedule import compile_program, programs


def verify_plan(p, leases, selected, stored, group, spec):
    setup = stored["setup"]
    scope = setup["receiver"]
    policy = setup["policy"]
    mode = setup["mode"]
    arch = "im2col" if mode == "direct" else "winograd"
    arity = 1 if scope == "relu" else 2
    assert len(leases) == spec["tile_count"]
    assert stored["tiles"] == [[row["key"], row["family"]] for row in group]
    for i, row in enumerate(group):
        ordered = row[arch]["order"]
        options = [stage[scope] for stage in row[arch]["stages"]]
        threshold = Fraction(row["amplitude"], spec["tolerance_denominator"])
        latest = 0
        if policy != "wide":
            for j, (lo, hi, observed, _, _) in enumerate(options):
                assert lo <= hi and observed <= hi
                if (observed if policy == "realized" else hi) <= threshold:
                    latest = j
        assert set(stored["selected"][i]) == set(ordered[:latest]) == set(selected[i])
    for i, ((beg, end), outputs) in enumerate(zip(leases, p.faces, strict=True)):
        events = p.events[p.tile_boundaries[i]:p.tile_boundaries[i + 1]]
        counts = Counter(event.kind for event in events)
        planned = selected[i % len(group)]
        total = 36 if mode == "direct" else 16
        assert counts["matrix"] == counts["F"] == 2 * total - len(planned)
        assert counts["cast_launch"] == counts["cast_commit"] == len(planned)
        assert counts["consumer"] == len(outputs) == 4 // arity and counts["receiver_reserve"] == 1
        assert counts["R"] == (32 if mode == "external" else 8)
        assert counts["observe"] == (policy == "charged")
        if policy == "charged":
            assert next(event.duration for event in events if event.kind == "observe") == (
                total * spec["observer_ticks_per_packet"])
        for consumer in outputs:
            assert p.events[consumer].duration == spec["downstream_operation_ticks"]
            faces = [node for node, _ in p.events[consumer].parents if p.events[node].kind != "consumer"]
            assert len(faces) == arity
            for node in faces:
                event = p.events[node]
                if mode == "local":
                    (event,) = [p.events[parent] for parent, _ in event.parents if p.events[parent].kind == "R"]
                assert (beg, 0) in event.parents
        assert outputs[-1] == end
        slots = spec["downstream_reservations"]
        assert p.events[beg].parents == (((leases[i - slots][1], 0),) if i >= slots else ())


def verify_bound(p, bound, spec):
    ticks = spec["token_ticks"]
    pattern = spec["tiles_per_input_pattern"]
    window = periodic_input(p, spec["tile_count"], pattern)
    durations = [ticks if kind in "FR" else d for kind, d, _ in window]
    dependencies = {(src, dst, durations[src] + lag, back)
                    for dst, (_, _, parents) in enumerate(window) for src, back, lag in parents}
    ratio = Fraction(*bound["relaxed"])
    records = list(map(tuple, bound["cycle"]))
    assert all(edge in dependencies for edge in records)
    assert [a[1] for a in records] == [b[0] for b in records[1:] + records[:1]]
    assert ratio == Fraction(sum(edge[2] for edge in records), sum(edge[3] for edge in records))
    offsets = bound["potential"]
    assert len(offsets) == len(window)
    for begin, end, gap, period in dependencies:
        assert offsets[end] - offsets[begin] >= gap * ratio.denominator - period * ratio.numerator
    work = sum(ticks for kind, _, _ in window if kind in "FR")
    assert bound["shared_work"] == work
    return max(ratio, work), len(dependencies)


def verify_receiver_storage(p, timeline, leases, capacity):
    events = Counter()
    for start, release in leases:
        assert timeline[start] <= timeline[release]
        events[timeline[start]] += 1
        events[timeline[release]] -= 1
    used = 0
    for _, delta in sorted(events.items()):
        used += delta
        assert 0 <= used <= capacity
    assert used == 0


def compare(cases):
    family = defaultdict(dict)
    counts = Counter()
    comparisons = Counter()
    examples = {}
    for case in cases:
        key = case["setup"]
        for calendar, result in case["schedules"].items():
            grouping = (tuple(key["cohort"]), tuple(key["rate"]), key["result_bytes"], key["receiver"], calendar)
            family[grouping][key["mode"], key["policy"]] = result
            prefix = f"{key['receiver']}/{key['mode']}/{key['policy']}"
            counts[f"{prefix}/settings"] += 1
            counts[f"{prefix}/has_period"] += result["upper"] is not None
            counts[f"{prefix}/at_bound"] += result["upper"] == result["lower"]
    for grouping, results in family.items():
        cohort, rate, capacity, scope, calendar = grouping
        for mode, policy in results:
            if policy == "wide":
                continue
            trial = results[mode, policy]
            base = results[mode, "wide"]
            prefix = f"{scope}/{mode}/{policy}"
            comparisons[f"{prefix}/compared"] += 1
            if trial["upper"] is not None and Fraction(*trial["upper"]) < Fraction(*base["lower"]):
                comparisons[f"{prefix}/proven_faster"] += 1
                if f"{prefix}/faster" not in examples:
                    examples[f"{prefix}/faster"] = [cohort, rate, capacity, calendar,
                                                    [base["lower"], base["upper"]],
                                                    [trial["lower"], trial["upper"]]]
            elif base["upper"] is not None and Fraction(*base["upper"]) < Fraction(*trial["lower"]):
                comparisons[f"{prefix}/proven_slower"] += 1
                if f"{prefix}/slower" not in examples:
                    examples[f"{prefix}/slower"] = [cohort, rate, capacity, calendar,
                                                    [base["lower"], base["upper"]],
                                                    [trial["lower"], trial["upper"]]]
            elif base["upper"] == base["lower"] == trial["upper"] == trial["lower"]:
                comparisons[f"{prefix}/proven_equal"] += 1
            else:
                comparisons[f"{prefix}/unresolved"] += 1
        for policy in {pol for _, pol in results}:
            for a, b in (("direct", "external"), ("direct", "local"), ("local", "external")):
                lhs, rhs = results[a, policy], results[b, policy]
                name = f"{scope}/{policy}/{a}-{b}"
                if lhs["upper"] is not None and Fraction(*lhs["upper"]) < Fraction(*rhs["lower"]):
                    comparisons[f"{name}/{a}_wins"] += 1
                elif rhs["upper"] is not None and Fraction(*rhs["upper"]) < Fraction(*lhs["lower"]):
                    comparisons[f"{name}/{b}_wins"] += 1
                else:
                    comparisons[f"{name}/unresolved"] += 1
    return counts, comparisons, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    arg = parser.parse_args()
    saved = json.loads(gzip.decompress((arg.directory / "summary.json.gz").read_bytes()))
    edges = schedules = 0
    for (setup, group, spec, link), case in zip(programs(), saved["cases"], strict=True):
        assert json.loads(json.dumps(setup)) == case["setup"]
        p, leases, selected = compile_program(setup, group, spec, link)
        lower, checked = verify_bound(p, case["bound"], spec)
        edges += checked
        verify_plan(p, leases, selected, case, group, spec)
        assert set(case["schedules"]) == set(spec["calendars"])
        for calendar, item in case["schedules"].items():
            assert Fraction(*item["lower"]) == lower
            timeline, _, _ = replay(p, calendar, spec["token_ticks"], True)
            assert timeline[p.faces[-1][-1]] == item["last"]
            check_storage(p, timeline, setup["result_bytes"], link["raw_slots"])
            verify_receiver_storage(p, timeline, leases, spec["downstream_reservations"])
            witness = item["witness"]
            if witness is not None:
                check(p, witness, spec, calendar)
                assert Fraction(*item["upper"]) == Fraction(witness["period"], witness["patterns"])
                assert Fraction(*item["upper"]) >= lower
                schedules += 1
            else:
                assert item["upper"] is None
    counts, comparisons, examples = compare(saved["cases"])
    audit = dict(cases=len(saved["cases"]), cycle_edges=edges, witnessed_schedules=schedules,
                 counts=counts, comparisons=comparisons, examples=examples)
    (arg.directory / "audit.json").write_text(json.dumps(audit, sort_keys=True, indent=2) + "\n")
    print(json.dumps({key: audit[key] for key in ("cases", "cycle_edges", "witnessed_schedules")}), flush=True)


if __name__ == "__main__":
    main()
