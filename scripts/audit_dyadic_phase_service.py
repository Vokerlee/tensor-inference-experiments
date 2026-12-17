"""Price availability of parity for exact return partitions on frozen captures."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from audit_dyadic_reduction_partition import PROFILES, captured_reductions
from audit_receiver_partitions import fixtures
from dyadic_phase_service import PhaseJob, PhaseProfile, schedule_phase, service, suffix_phase_readiness, useful_phase_requests
from dyadic_reduction_partition import accepts, build_groups, grouped_subtotals, summarize
from dyadic_timed_return import timed_return


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-17-dyadic-reduction-partition"
TIMINGS = ("fp32-return", "tight-outer", "shared-deadline")
# Lead over the matrix partial's availability, probe/read/message budgets, guard width.
SYSTEMS = {
    "at-return-tap": (PhaseProfile(0, 512, None, 16), 32),
    "early-tap": (PhaseProfile(4, 512, None, 16), None),
    "early-tap-paid": (PhaseProfile(4, 512, None, 16), 32),
    "early-tap-slow": (PhaseProfile(4, 64, None, 16), 32),
    "ahead-tap-paid": (PhaseProfile(8, 512, None, 16), 32),
    "early-sidecar": (PhaseProfile(4, 512, 256, 16), 32),
    "shared-return": (PhaseProfile(4, 512, None, 256, True), 32),
    "sparse-sidecar": (PhaseProfile(4, 512, 256, 16), 32),
    "slack-cancel": (PhaseProfile(8, 512, None, 16), 128),
    "slack-cancel-masked": (PhaseProfile(8, 512, None, 16), 128),
}


def controls():
    jobs = (PhaseJob(4, 2), PhaseJob(4, 2))
    events, reserved = schedule_phase(jobs, (0, 1), PhaseProfile(2, 2, 16, 1, True))
    assert tuple((e.read, e.probe, e.message_start, e.message) for e in events) == ((-2, 0, 2, 4), (0, 2, 4, 6))
    assert reserved == ((2, 4), (4, 6))
    assert suffix_phase_readiness(((2, 5), (2, 3), (4, None)), (3, 7, 5)) == (
        (7, 7), (7, 7), (5, None), (None, None),
    )
    checked = 3
    for units in product((None, 0, 1, 2), repeat=5):
        widths = tuple((u,) for u in units)
        times = (2, 3, 1, 7, 6)
        whole = suffix_phase_readiness(widths, times)
        for start, (ready,) in enumerate(whole):
            minimum = min((u for u in units[start:] if u is not None), default=None)
            expected = max((time for u, time in zip(units[start:], times[start:], strict=True)
                            if u is not None and u == minimum), default=None)
            assert ready == expected
            checked += 1
    atoms = ((8,), (1,))
    groups = build_groups(atoms, (0, 1), (6, 8), set(), 1, 5, 1)
    bounds = (((0, 12, 0, 0),), ((0, 1, 0, 0),), ((0, 0, 0, 0),))
    phase = (bounds[0], ((0, 1, 1, 1),), bounds[-1])
    for event, expected in ((0, 0), (1, 1)):
        outcome = timed_return(groups, (0, 1), (6, 8), 1, 3, 2, 0, None,
                               bounds, phase, ((event,), (event,), (None,)), (), None)
        assert not outcome.complete and len(outcome.state.stops) == expected
        checked += 1
    atoms = ((0,), (8,), (1,))
    groups = build_groups(atoms, (0, 1, 2), (6, 8, 9), set(), 1, 5, 1)
    bounds = (((0, 12, 0, 0),), ((0, 12, 0, 0),), ((0, 1, 0, 0),), ((0, 0, 0, 0),))
    phase = (bounds[0], bounds[1], ((0, 1, 1, 1),), bounds[-1])
    ready = ((0,), (0,), (0,), (None,))
    options = (groups, (0, 1, 2), (6, 8, 9), 1, 3, 2, 0, None, bounds, phase, ready, (), 1)
    cancelled = timed_return(*options, cancellation_only=True)
    no_phase = timed_return(*options[:8], bounds, bounds, ready, (), None)
    assert not cancelled.complete and not no_phase.complete
    assert cancelled.state.stops == (1,) and no_phase.state.stops == (1, 2)
    assert cancelled.guard_ticks == 1 and cancelled.last_decision == 2
    # The suffix bit can be skipped while the prefix has headroom, but
    # after adding the value at the precision cliff it can rule out a cut.
    atom_bounds = (((1, 1, 0, 1),), ((-7, 7, 0, 1),), ((0, 1, 0, 1),))
    tail_bounds = (((-6, 9, 1, 1),), ((-7, 8, 1, 0),), ((0, 1, 1, 1),), ((0, 0, 0, 0),))
    masked, need = useful_phase_requests(atom_bounds, tail_bounds, 3)
    assert need == ((False,), (False,), (True,), (False,))
    assert masked == ((None,), (None,), (0,))
    return checked + 5


def parent_cases():
    manifest = json.loads((PARENT / "index.json").read_bytes())
    raw = (PARENT / "evidence.zip").read_bytes()
    expected, = [f for f in manifest["files"] if f["archive"] == "evidence.zip"]
    assert sha256(raw).hexdigest() == expected["sha256"]
    with ZipFile(PARENT / "evidence.zip") as archive:
        data = json.loads(gzip.decompress(archive.read("report.json.gz")))
    return {(case["domain"], tuple_key(case["identity"]), case["route"], case["receiver"]): case for case in data["cases"]}


def tuple_key(identity):
    return json.dumps(identity, separators=(",", ":"))


def encode_outcome(outcome, events=()):
    horizon = outcome.last_decision
    spent = (sum(e.read_cost for e in events if e.read <= horizon),
             sum(e.probes for e in events if e.probe <= horizon),
             sum(e.message_bytes for e in events if e.message_start <= horizon))
    return dict(complete=outcome.complete, returned=outcome.state.returned, stops=outcome.state.stops,
                disposition=horizon, rejects=outcome.rejected, guard_lanes=outcome.guard_lanes,
                guard_ticks=outcome.guard_ticks, guard_misses=outcome.missed_after_check,
                phase_misses=outcome.late_rejections, phase_miss_ticks=outcome.late_ticks, spend=spent)


def phase_jobs(widths, observed):
    jobs = []
    for span, units in zip(widths, observed, strict=True):
        lanes = sum(u is not None for u in units)
        jobs.append(PhaseJob(((span + 63) // 64) * lanes, (lanes + 7) // 8))
    return jobs


def run_timing(atoms, widths, unit_rows, bounds, ordinary, phases, timing, archived):
    inner, outer, length, spacing, lease, adds, link, drain = PROFILES[timing]
    releases = tuple(i * spacing for i in range(len(atoms)))
    expirations = tuple(r + lease for r in releases)
    deadline = None if drain is None else releases[-1] + drain
    groups = build_groups(atoms, releases, expirations, set(), length, inner, adds)
    all_ready = tuple(tuple(-1 if u is not None else None for u in row)
                      for row in suffix_phase_readiness(unit_rows, (0,) * len(atoms)))
    def run(hold, observed, ready, blocks, rate, cancellation=False):
        outcome = timed_return(groups, releases, expirations, len(atoms[0]), outer, link, hold, deadline,
                               ordinary, observed, ready, blocks, rate, cancellation)
        if outcome.complete:
            grouped = grouped_subtotals(atoms, outcome.state.stops)
            assert accepts(summarize(grouped), outer)
        return outcome
    phases_by_service = {}
    masked, needed = useful_phase_requests(bounds, phases, outer, first_eligible_stop=2)
    for name, (budget, rate) in SYSTEMS.items():
        observed = unit_rows
        if name == "sparse-sidecar":
            observed = tuple(tuple(u if i < 8 else None for i, u in enumerate(row)) for row in unit_rows)
        if name == "slack-cancel-masked":
            observed = masked
        events, blocks = schedule_phase(phase_jobs(widths, observed), releases, budget)
        ready = suffix_phase_readiness(observed, tuple(e.message for e in events))
        if name == "slack-cancel-masked":
            ready = tuple(tuple(t if keep else None for t, keep in zip(row, mask, strict=True))
                          for row, mask in zip(ready, needed, strict=True))
        phases_by_service[name] = (ready, blocks, rate, events)
    records = {}
    for hold in (0, 1):
        outcomes = records[str(hold)] = {}
        for label, inputs in (("range", ordinary), ("free", phases)):
            outcome = run(hold, inputs, all_ready, (), None)
            old_outcome, issued, rejects = archived["guarded" if label == "range" else "phase"][str(hold)]
            observed = [outcome.state.returned, list(outcome.state.stops)] if outcome.complete else None
            assert (observed, len(outcome.state.stops), outcome.rejected) == (old_outcome, issued, rejects)
            outcomes[label] = encode_outcome(outcome)
        outcomes["range-paid"] = encode_outcome(run(hold, ordinary, all_ready, (), 32))
        for name, (ready, blocks, rate, events) in phases_by_service.items():
            cancel = name.startswith("slack-cancel")
            billed = events
            if name == "slack-cancel-masked" and service(len(atoms[0]), rate) > link - 1 - hold:
                ready = tuple(tuple(None for _ in row) for row in ready)
                billed = ()
            outcome = run(hold, phases, ready, blocks, rate, cancel)
            if cancel and outcomes["range"]["complete"]:
                assert outcome.complete and outcome.state.returned == outcomes["range"]["returned"]
                assert outcome.state.stops == outcomes["range"]["stops"]
            outcomes[name] = encode_outcome(outcome, billed)
    return records


def assess(case, reference, counts):
    archived = {(r["format"], r["row"], tuple(r["lanes"])): r for r in reference["records"]}
    rows = []
    for fmt, row, selected, captured in captured_reductions(case):
        atoms, ordinary, phases, _, bounds, widths = captured
        units = tuple(tuple(cell[2] for cell in atom) for atom in bounds)
        expected = archived[(fmt, row, selected)]
        outcomes = {t: run_timing(atoms, widths, units, bounds, ordinary, phases, t, expected["profiles"][t]) for t in TIMINGS}
        counts["record rows"] += 1
        counts["service profiles"] += sum(len(records) for profile in outcomes.values() for records in profile.values())
        rows.append(dict(format=fmt, row=row, lanes=selected, n=len(atoms), timings=outcomes))
    return dict(domain=case.domain, identity=case.identity, route=case.route, receiver=case.receiver, records=rows)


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
    report = dict(controls=checked, counts=counts, cases=cases)
    serialized = json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":"))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(serialized.encode(), mtime=0))
    print(f"{checked} exact phase timing controls and {len(cases)} geometry fixtures", flush=True)


if __name__ == "__main__":
    main()
