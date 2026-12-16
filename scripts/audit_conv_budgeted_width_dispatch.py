"""Audit causal mask choices and compare them against unchanged guard baselines."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
import json
from pathlib import Path

from audit_conv_lend_link_slots import check_storage, replay
from audit_conv_lend_period_witness import check
from audit_conv_receiver_schedule import verify_bound
from conv_budgeted_width_dispatch import LIVE, inputs, settings
from conv_causal_width import compiled, observer_cost
from conv_timed_mask_search import timed_packets


def work_floor(mask_size, setup, ticks):
    latency, interval, slots, issue, _, _ = setup["rate"]
    matrix = 2 * len(LIVE) - mask_size
    returns = 24 if setup["mode"] == "external" else 4
    return max(issue * matrix, interval * mask_size, Fraction(latency * mask_size, slots), ticks * (matrix + returns))


def independent_choice(selector, setup, allowed, ticks):
    order = [p for p in LIVE if p in allowed]
    if selector == "quota":
        cap = min(range(len(order) + 1), key=lambda k: (work_floor(k, setup, ticks), k))
        n = len(order)
        boundaries = [(i * cap + n // 2) // n for i in range(n + 1)] if n else [0]
        return sorted(p for j, p in enumerate(order) if boundaries[j] < boundaries[j + 1])
    if selector == "greedy":
        sizes, selected = [], []
        for p in LIVE:
            wide = timed_packets([*sizes, 2], setup["rate"], ticks)
            if p in allowed:
                narrow = timed_packets([*sizes, 1], setup["rate"], ticks)
                if narrow < wide:
                    sizes.append(1)
                    selected.append(p)
                    continue
            sizes.append(2)
        return sorted(selected)
    assert selector == "local_oracle"
    best = None
    for bits in range(1 << len(allowed)):
        choice = tuple(allowed[j] for j in range(len(allowed)) if bits & (1 << j))
        sizes = [1 if p in choice else 2 for p in LIVE]
        local = timed_packets(sizes, setup["rate"], ticks)
        edge = work_floor(len(choice), setup, ticks)
        score = (max(local, edge), len(choice), choice)
        if best is None or score < best:
            best = score
    return list(best[2])


def check_decision(record, setup, group, guard, selector, ticks):
    masks = []
    accepted = []
    for row in group:
        allowed = sorted(int(j) for j, plane in row["planes"].items()
                         if plane[setup["policy"]] <= guard["int8_limit"])
        chosen = independent_choice(selector, setup, allowed, ticks)
        assert set(chosen).issubset(allowed)
        for j, plane in row["planes"].items():
            if int(j) in chosen:
                assert plane["peak"] <= guard["int8_limit"]
            else:
                assert plane["bf16_exact"]
        accepted.append(allowed)
        masks.append(chosen)
    assert record["allowed"] == accepted and record["masks"] == masks
    return masks


def check_costs(p, record, setup, guard, spec, selector_ticks):
    early, late = observer_cost(setup["policy"], setup["channels"], guard)
    charged_early, charged_late = (early + selector_ticks, 0) if early else (0, late + selector_ticks)
    assert record["costs"] == [charged_early, charged_late]
    for i in range(spec["tile_count"]):
        chosen = record["masks"][i % len(record["masks"])]
        begin, end = p.tile_boundaries[i:i + 2]
        events = p.events[begin:end]
        counts = Counter(event.kind for event in events)
        assert counts["matrix"] == counts["F"] == 2 * len(LIVE) - len(chosen)
        assert counts["cast_launch"] == counts["cast_commit"] == len(chosen)
        assert sum(e.duration for e in events if e.kind == "observe_source") == charged_early
        assert sum(e.duration for e in events if e.kind == "observe") == charged_late
        if charged_early:
            ready = next(j for j in range(begin, end) if p.events[j].kind == "format_ready")
        elif charged_late:
            ready = next(j for j in range(begin, end) if p.events[j].kind == "observe")
        else:
            ready = next(j for j in range(begin, end) if p.events[j].kind == "transform")
        assert all((ready, 0) in event.parents for event in events if event.kind in ("reserve", "cast_launch"))


def audit_timing(record, setup, group, spec, link, guard, masks, selector_ticks):
    p, translated, _ = compiled(setup, group, spec, link, guard, masks=masks, selector_ticks=selector_ticks)
    assert translated == masks
    check_costs(p, record, setup, guard, spec, selector_ticks)
    lower, edges = verify_bound(p, record["cycle"], spec)
    assert set(record["schedules"]) == set(spec["calendars"])
    found = 0
    for calendar, item in record["schedules"].items():
        assert Fraction(*item["lower"]) == lower
        timeline, _, _ = replay(p, calendar, spec["token_ticks"], True)
        assert timeline[p.faces[-1][-1]] == item["final"]
        check_storage(p, timeline, guard["result_bytes"], link["raw_slots"])
        if item["witness"] is not None:
            cert = item["witness"]
            check(p, cert, spec, calendar)
            assert lower <= Fraction(*item["upper"]) == Fraction(cert["period"], cert["patterns"])
            found += 1
        else:
            assert item["upper"] is None
    return edges, found


def resource_key(setup):
    return tuple(setup["cohort"]), setup["channels"], setup["rate_id"], setup["mode"], setup["policy"]


def classify(a, b):
    a_low, a_high = a
    b_low, b_high = b
    if a_high is not None and Fraction(*a_high) < Fraction(*b_low):
        return "faster"
    if b_high is not None and Fraction(*b_high) < Fraction(*a_low):
        return "slower"
    if a_high == a_low == b_high == b_low:
        return "equal"
    return "unresolved"


def summary(records, verified):
    prior = {resource_key(item["setup"]): item["intervals"] for item in verified["periods"]}
    counts, result = Counter(), []
    for row in records:
        setup = row["setup"]
        key = resource_key(setup)
        intervals = {cal: [a["lower"], a["upper"]] for cal, a in row["schedules"].items()}
        references = {"automatic": prior[key], "wide": prior[(*key[:-1], "wide")],
                      "direct": prior[(*key[:3], "direct", "encoded")]}
        for calendar, outcome in intervals.items():
            for kind, other in references.items():
                label = f"{setup['policy']}/{row['selector']}/rate{setup['rate_id']}/{kind}"
                status = classify(outcome, other[calendar])
                counts[f"{label}/{status}"] += 1
        result.append(dict(setup=setup, selector=row["selector"], intervals=intervals,
                           comparisons=references, allowed_counts=list(map(len, row["allowed"])),
                           chosen_counts=list(map(len, row["masks"])), cycle_labels=row["cycle"]["cycle_leases"]))
    return counts, result


def local_ready_graph(durations, rate, ticks, lhs_slots):
    latency, interval, slots, issue, _, _ = rate
    ends = [0]
    launches, commits, issues = [], [], []
    feed = 0
    matrix = 0

    def event(dependencies, duration):
        value = max(ends[source] + lag for source, lag in dependencies)
        ends.append(value + duration)
        return len(ends) - 1

    for duration in durations:
        if duration == 1:
            parents = [(0, 0)]
            if launches:
                parents.append((launches[-1], interval))
            if len(commits) >= slots:
                parents.append((commits[-slots], 0))
            launches.append(event(parents, 0))
            commits.append(event([(launches[-1], latency), (matrix, 0), (commits[-1] if commits else 0, 0)], 0))
        for _ in range(duration):
            parents = [(feed, 0), (commits[-1] if commits else 0, 0)]
            if len(issues) >= lhs_slots:
                parents.append((issues[-lhs_slots], 0))
            feed = event(parents, ticks)
            issues.append(event([(feed, 0), (matrix, 0)], 0))
            matrix = event([(issues[-1], 0)], issue)
    return ends[matrix]


def verify_lease_bounds(records, dispatch, guard, spec, link, rates, groups):
    expected = {(tuple(setup["cohort"]), setup["channels"]): group
                for setup, _, group in settings(dispatch, guard, rates, groups)
                if setup["channels"] == 256 and setup["policy"] == "peak" and setup["rate_id"] == 1}
    assert {(tuple(r["setup"]["cohort"]), r["setup"]["channels"]) for r in records} == expected.keys()
    audited = []
    for record in records:
        setup = record["setup"]
        group = expected[tuple(setup["cohort"]), setup["channels"]]
        assert setup["policy"] == "peak" and setup["rate"] == list(rates[1])
        allowed = [sorted(int(j) for j, p in row["planes"].items() if p["peak"] <= guard["int8_limit"])
                   for row in group]
        assert allowed == record["allowed"]
        expected_minima = []
        for planes in allowed:
            best = None
            for bits in range(1 << len(planes)):
                mask = tuple(planes[j] for j in range(len(planes)) if bits & (1 << j))
                durations = [1 if j in mask else 2 for j in LIVE]
                span = local_ready_graph(durations, setup["rate"], spec["token_ticks"], link["lhs_slots"])
                choice = (span, mask)
                if best is None or choice < best:
                    best = choice
            expected_minima.append(best)
        assert json.loads(json.dumps(expected_minima)) == record["minima"]
        early, late = observer_cost("peak", setup["channels"], guard)
        frontend = 32 + max(setup["rate"][4], early) + late
        lower = Fraction(sum(frontend + span for span, _ in expected_minima), link["raw_slots"])
        assert record["frontend"] == frontend and Fraction(*record["lower"]) == lower
        audited.append(record)
    return audited


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    arg = parser.parse_args()
    saved = json.loads(gzip.decompress((arg.directory / "summary.json.gz").read_bytes()))
    dispatch, guard, spec, link, rates, groups, verified = inputs()
    edges = schedules = 0
    for (setup, selector, group), record in zip(settings(dispatch, guard, rates, groups), saved["timed"], strict=True):
        assert json.loads(json.dumps(setup)) == record["setup"] and selector == record["selector"]
        masks = check_decision(record, setup, group, guard, selector, spec["token_ticks"])
        checked, found = audit_timing(record, setup, group, spec, link, guard, masks,
                                     dispatch["selector_ticks"][selector])
        edges += checked
        schedules += found
    counts, details = summary(saved["timed"], verified)
    lease_bounds = verify_lease_bounds(saved["source_lease_bounds"], dispatch, guard, spec, link, rates, groups)
    data = dict(counts=counts, details=details, edges=edges, schedules=schedules, programs=len(details),
                source_lease_bounds=lease_bounds)
    (arg.directory / "audit.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"edges": edges, "schedules": schedules, "programs": len(details)}), flush=True)


if __name__ == "__main__":
    main()
