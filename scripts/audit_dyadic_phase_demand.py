"""Measure causal single-lane phase requests on matched exact-return traces."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from audit_dyadic_phase_service import parent_cases, tuple_key
from audit_dyadic_reduction_partition import PROFILES, captured_reductions
from audit_receiver_partitions import fixtures
from dyadic_phase_demand import DemandBudget, demand_return, dependencies
from dyadic_phase_service import useful_phase_requests
from dyadic_reduction_partition import build_groups
from dyadic_timed_return import timed_return
from ltx_archived_demand_panels import panels


ROOT = Path(__file__).resolve().parents[1]
TIMINGS = ("fp32-return", "tight-outer", "shared-deadline", "slow-return")
DEMAND = {
    # Two independent configurations of the already-read local bitplanes.
    "local-fused-short": DemandBudget(4, 8, 128, 16, None, True),
    "local-fused-ahead": DemandBudget(8, 16, 128, 16, None, True),
    # Four stages must fit one declared cycle in the fused control.
    "sidecar-fused-ahead": DemandBudget(8, 16, 128, 16, 64, True),
    # Phases are read only after selection in the serialized machine.
    "local-serialized-ahead": DemandBudget(8, 16, 128, 64, None, False),
    "post-local-operands": DemandBudget(8, 16, 128, 16, None, True, True),
    "post-local-reuse": DemandBudget(8, 16, 128, 16, None, True, True, 8),
}


def controls():
    checked = 0
    release = (0, 1, 2)
    expiry = (6, 8, 9)
    widths = (8, 8, 8)
    ordinary = (((0, 12, 0, 0), (0, 12, 0, 0)),
                ((0, 12, 0, 0), (0, 12, 0, 0)),
                ((0, 1, 0, 0), (0, 1, 0, 0)),
                ((0, 0, 0, 0), (0, 0, 0, 0)))
    needed = ((False, False), (False, False), (True, True), (False, False))
    support = (((), ()), ((), ()), ((2,), (2,)), ((), ()))
    for failing in (0, 1):
        final = tuple(int(i == failing) for i in range(2))
        atoms = ((0, 0), (8, 8), final)
        phase = (*ordinary[:2], tuple((0, 1, 1, bit) for bit in final), ordinary[-1])
        groups = build_groups(atoms, release, expiry, set(), 1, 6, 1)
        none_ready = tuple(tuple(None for _ in row) for row in ordinary)
        base = timed_return(groups, release, expiry, 2, 3, 2, 0, None, ordinary, ordinary, none_ready, (), None)
        assert not base.complete and base.state.stops == (1, 2)
        for label, budget in DEMAND.items():
            got = demand_return(base, groups, release, expiry, 2, 3, 2, ordinary, phase, needed, support, widths, budget)
            if budget.fused:
                assert got["queries"] == 1
                assert got["words"] == (0 if budget.partial_reads_per_tick is not None else 1)
                assert got["partial_reads"] == int(budget.partial_reads_per_tick is not None)
                assert (got["observation"] is not None) == (failing == 0)
                if got["observation"]:
                    assert got["observation"] == (2, 0, (2,), 3 if budget.post_local else 2)
                    assert got["returns"] == 1 and got["discarded_local_ticks"] == int(budget.post_local)
                else:
                    assert got["returns"] == 2
                assert got["bitmap_bytes"] == (8 if label.startswith("sidecar") else 0)
            else:
                assert got["returns"] == 2 and got["queries"] == 0
            checked += 1
    return checked


def compare(captured, reference=None):
    atoms, ordinary, phases, _, bounds, widths = captured
    supports = dependencies(bounds, phases)
    empty_times = tuple(tuple(None for _ in row) for row in ordinary)
    result = {}
    for timing in TIMINGS:
        local_bits, outer_bits, cap, spacing, lease, adds, link, drain = PROFILES[timing]
        release = tuple(i*spacing for i in range(len(atoms)))
        expiry = tuple(r + lease for r in release)
        deadline = None if drain is None else release[-1] + drain
        groups = build_groups(atoms, release, expiry, set(), cap, local_bits, adds)
        _, needed = useful_phase_requests(bounds, phases, outer_bits, first_eligible_stop=2)
        traces = {}
        for hold in (0, 1):
            base = timed_return(groups, release, expiry, len(atoms[0]), outer_bits, link,
                                hold, deadline, ordinary, ordinary, empty_times, (), None)
            if reference is not None:
                old, returned, rejects = reference["profiles"][timing]["guarded"][str(hold)]
                observed = [base.state.returned, list(base.state.stops)] if base.complete else None
                assert (observed, len(base.state.stops), base.rejected) == (old, returned, rejects)
            traces[str(hold)] = {
                "baseline": dict(complete=base.complete, returns=len(base.state.stops), returned=base.state.returned)
            }
            for label, budget in DEMAND.items():
                traces[str(hold)][label] = demand_return(base, groups, release, expiry, len(atoms[0]), outer_bits,
                                                        link, ordinary, phases, needed, supports, widths, budget)
        result[timing] = traces
    return result


def assess(case, reference, counts):
    archived = {(r["format"], r["row"], tuple(r["lanes"])): r for r in reference["records"]}
    rows = []
    for fmt, row, selected, captured in captured_reductions(case):
        expected = archived[(fmt, row, selected)]
        outcomes = compare(captured, expected)
        counts["record rows"] += 1
        counts["service profiles"] += sum(len(records) for profile in outcomes.values() for records in profile.values())
        rows.append(dict(format=fmt, row=row, lanes=selected, timings=outcomes))
    return dict(domain=case.domain, identity=case.identity, route=case.route, receiver=case.receiver, records=rows)


def full_ltx(counts):
    cases = {}
    for index, key, row, panel, captured in panels():
        identity = (index, key)
        if identity not in cases:
            cases[identity] = dict(domain="ltx-native-panel", identity=identity, route="direct",
                                   receiver="before-bias", records=[])
        outcomes = compare(captured)
        counts["record rows"] += 1
        counts["service profiles"] += sum(len(records) for profile in outcomes.values() for records in profile.values())
        cases[identity]["records"].append(dict(format="int8-rne", row=row, panel=panel,
                                               lanes=tuple(range(128)), timings=outcomes))
    assert len(cases) == 2 and sum(len(c["records"]) for c in cases.values()) == 24
    return tuple(cases.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    checked = controls()
    baseline = parent_cases()
    counts = Counter()
    cases = []
    for case in fixtures():
        reference = baseline[(case.domain, tuple_key(case.identity), case.route, case.receiver)]
        cases.append(assess(case, reference, counts))
        if case.domain == "wan" or len(cases) % 25 == 0:
            print(f"{len(cases)} geometries checked", flush=True)
    assert len(cases) == 199
    cases.extend(full_ltx(counts))
    report = dict(controls=checked, counts=counts, cases=cases)
    serialized = json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":"))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(serialized.encode(), mtime=0))
    print(f"{checked} exact demand timing controls and {len(cases)} geometry fixtures", flush=True)


if __name__ == "__main__":
    main()
