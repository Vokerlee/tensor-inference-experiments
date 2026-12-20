"""Check feasible exact placements under repeated nonpreemptive result grants."""

import argparse
from collections import defaultdict
from pathlib import Path
import json

from result_port_arrival_phase import GradientControl, gradient, sana


BURSTS = 8
PHASE_DIVISOR = 8
SHARES = (0, 1, 2, 4)
SHARE_DIVISOR = 32


def exclude(start, ticks, windows, index):
    """Keep a whole native operation out of every reserved interval."""
    while index < len(windows):
        lower, upper = windows[index]
        if start + ticks <= lower:
            break
        if start < upper:
            start = upper
        index += 1
    return start, index


def retime(plan, releases, duration, offset):
    """Use a periodic reservation or request-priority arbitration on one port."""
    result = set(plan.result)
    started = [0] * len(plan.parents)
    finished = started.copy()
    spans = []
    index = 0
    port_ready = 0
    reserved = [] if offset is None else [(r + offset, r + offset + duration) for r in releases]

    def grant(release):
        nonlocal port_ready
        begin = max(port_ready, release)
        port_ready = begin + duration
        spans.append((begin, port_ready))

    for i in plan.order:
        ready = max((finished[p] for p in plan.parents[i]), default=0)
        ticks = plan.duration[i]
        if i in result:
            if offset is not None:
                ready, index = exclude(ready, ticks, reserved, index)
            else:
                ready = max(ready, port_ready)
                while index < len(releases) and releases[index] <= ready:
                    grant(releases[index])
                    ready = max(ready, port_ready)
                    index += 1
                port_ready = ready + ticks
        started[i] = ready
        finished[i] = ready + ticks
    if offset is None:
        for release in releases[index:]:
            grant(release)
    else:
        spans = reserved
    return started, finished, spans


def audit(plan, started, finished, grants, releases, waiting, duration):
    work = defaultdict(int)
    for i, (resource, ticks, _, _) in enumerate(plan.cal.tasks):
        if ticks:
            for port in {resource, *plan.cal.exclusive_accesses.get(i, ())}:
                work[port] += ticks
    if isinstance(plan.cal, GradientControl):
        plan.cal.trace_native_chain = not grants
    plan.cal.audit(started, finished, work)
    windows = sorted([*grants, *((started[i], finished[i]) for i in plan.result)])
    assert all(older[1] <= newer[0] for older, newer in zip(windows, windows[1:]))
    assert len(grants) == len(releases)
    assert all(release <= start <= release + waiting and end - start == duration
               for release, (start, end) in zip(releases, grants, strict=True))
    return max((a - r for (a, _), r in zip(grants, releases, strict=True)), default=0)


def independent_controls():
    # A two-tick native operation fits against a half-open reservation,
    # whereas a three-tick operation must wait through both windows.
    windows = [(4, 6), (7, 9)]
    assert exclude(2, 2, windows, 0) == (2, 0)
    assert exclude(2, 3, windows, 0) == (9, 2)
    assert exclude(6, 1, windows, 0) == (6, 1)
    assert exclude(10, 4, windows, 0) == (10, 2)


def isolated_blocking(plan, control):
    """Bound a single grant at the start of each coupled transfer."""
    limits = {name: tick - (name == "final") for name, tick in control.items()}
    deficits = {name: plan.base[name] - deadline for name, deadline in limits.items()
                if plan.base[name] > deadline}
    if deficits:
        return {"already_late_by": deficits, "transfers": {}}
    sensitivities = defaultdict(list)
    for position, i in enumerate(plan.result):
        if not plan.cal.exclusive_accesses.get(i):
            continue
        ready = plan.result_starts[position]
        candidates = [
            (deadline - ready - tail - (plan.suffix if name == "final" else 0), name)
            for name, deadline in limits.items()
            if (tail := plan.tails[name][i]) is not None
        ]
        if candidates:
            length, metric = min(candidates)
            assert length >= 0
            sensitivities[plan.cal.tasks[i][2]].append((length, metric, position))
    transfers = {}
    for kind, values in sorted(sensitivities.items()):
        minimum, metric, position = min(values)
        ready = plan.result_starts[position]
        hits = plan.projection(position, ready, minimum)
        misses = plan.projection(position, ready, minimum + 1)
        assert all(hits[name] <= limit for name, limit in limits.items())
        assert misses[metric] == limits[metric] + 1
        plan.verify(hits)
        plan.verify(misses)
        transfers[kind] = dict(minimum=minimum, maximum=max(v[0] for v in values),
                               count=len(values), limiting_endpoint=metric)
    return {"already_late_by": {}, "transfers": transfers}


def prospective_screen(resident, incumbent, period, duration):
    """Charge every possible burst released strictly before each target."""
    rows = {}
    for name, end in incumbent.items():
        deadline = end - (name == "final")
        releases = min(BURSTS, (deadline + period - 1) // period)
        blocking = releases * duration
        rows[name] = dict(deadline=deadline, native_tick=resident[name], max_released_work=blocking,
                          passes=resident[name] + blocking <= deadline)
    return rows


def evaluate(plans, fallback):
    native = {mode: plan.base for mode, plan in plans.items()}
    isolated = isolated_blocking(plans["result"], native[fallback])
    period = native[fallback]["final"] // BURSTS
    max_packet = max(plan.duration[i] for plan in plans.values() for i in plan.result)
    # Under request priority, at most one already issued native operation
    # can delay each isolated burst. The same wait allowance also bounds
    # the fixed reservations.
    waiting = max_packet
    phases = list(range(PHASE_DIVISOR))
    policies = {"request_priority": None, "reserve_early": 0,
                "reserve_middle": waiting // 2, "reserve_late": waiting}
    cases = []
    for share in SHARES:
        duration = period * share // SHARE_DIVISOR
        assert duration + waiting < period
        screen = prospective_screen(native["result"], native[fallback], period, duration)
        histories = []
        for phase in phases if duration else phases[:1]:
            releases = [phase * period // PHASE_DIVISOR + i * period for i in range(BURSTS)] if duration else []
            results = {}
            for mode, plan in plans.items():
                profiles = {}
                for policy, offset in policies.items():
                    started, finished, grants = retime(plan, releases, duration, offset)
                    wait = audit(plan, started, finished, grants, releases, waiting, duration)
                    metrics = plan.measure(finished)
                    assert all(metrics[key] >= ticks for key, ticks in plan.base.items())
                    if not duration:
                        assert finished == plan.finish
                    profiles[policy] = dict(metrics=metrics, peak_lhs_slots=getattr(plan.cal, "peak_lhs", None),
                                            max_wait=wait, grants=grants)
                results[mode] = profiles
            histories.append(dict(phase=phase, releases=releases, routes=results))

        for name, bound in screen.items():
            if bound["passes"]:
                assert all(h["routes"]["result"]["request_priority"]["metrics"][name] <= bound["deadline"]
                           for h in histories)

        # Build a fixed comparator without choosing different policies
        # after seeing the phase. The request-priority incumbent protects
        # each early output at its actual value under the same workload.
        candidates = []
        for mode, plan in plans.items():
            for policy in policies:
                values = [h["routes"][mode][policy]["metrics"] for h in histories]
                matched = [h["routes"][fallback]["request_priority"]["metrics"] for h in histories]
                protects = all(all(v[key] <= control[key] for key in control if key != "final")
                               for v, control in zip(values, matched, strict=True))
                candidates.append(dict(route=mode, policy=policy, protects=protects,
                                       worst=max(v["final"] for v in values),
                                       total=sum(v["final"] for v in values),
                                       improvements=sum(v["final"] < c["final"]
                                                        for v, c in zip(values, matched, strict=True)),
                                       worst_delta=max(v["final"] - c["final"]
                                                       for v, c in zip(values, matched, strict=True))))
        ranking = lambda row: (row["worst"], row["total"], row["route"], row["policy"])
        eligible = [row for row in candidates if row["protects"]]
        winner = min(eligible, key=ranking)
        best_fixed_other = min((row for row in eligible if row["route"] != "result"), key=ranking)
        best_resident = min((row for row in eligible if row["route"] == "result"), key=ranking, default=None)
        cases.append(dict(share=share, duration=duration, screen=screen, histories=histories, candidates=candidates,
                          winner=winner, best_fixed_other=best_fixed_other, best_resident=best_resident))
    return dict(native=native, isolated=isolated, period=period, waiting=waiting, phases=phases,
                share_divisor=SHARE_DIVISOR,
                cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("gradient", "gradient16", "sana"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    independent_controls()
    if args.cohort == "sana":
        plans, _ = sana()
        baseline = "dma"
    else:
        plans, _ = gradient(16 if args.cohort == "gradient16" else 10)
        baseline = "packed"
    result = evaluate(plans, baseline)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
