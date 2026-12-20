"""Price simultaneous result and argument grants on frozen native calendars."""

import argparse
from collections import defaultdict, deque
from heapq import heappop, heappush
from itertools import product
import json
from pathlib import Path

from result_port_arrival_phase import GradientControl, gradient, sana
from result_port_burst_contract import BURSTS, PHASE_DIVISOR, SHARE_DIVISOR, exclude


PORTS = ("result", "argument")


def ports(plan, i):
    resource, ticks, _, _ = plan.cal.tasks[i]
    return frozenset((resource, *plan.cal.exclusive_accesses.get(i, ()))) if ticks else frozenset()


def clearance(plan, port_map):
    return {p: max(plan.duration[i] for i, used in enumerate(port_map) if p in used) for p in PORTS}


def merged_intervals(intervals):
    union = []
    for lo, hi in sorted(intervals):
        if union and lo <= union[-1][1]:
            union[-1] = union[-1][0], max(union[-1][1], hi)
        else:
            union.append((lo, hi))
    return union


def reserved_schedule(plan, port_map, grants):
    used_grants = [used.intersection(grants) for used in port_map]
    merged = {selected: merged_intervals(span for port in selected for span in grants[port])
              for selected in set(used_grants)}
    started = [0] * len(plan.parents)
    finished = started.copy()
    for i in plan.order:
        ready = max((finished[p] for p in plan.parents[i]), default=0)
        ticks = plan.duration[i]
        started[i] = exclude(ready, ticks, merged[used_grants[i]], 0)[0] if ticks else ready
        finished[i] = started[i] + ticks
    return started, finished, grants


def priority_schedule(plan, port_map, releases, duration):
    """Issue only against currently free endpoints and currently released work."""
    started = [None] * len(plan.parents)
    finished = started.copy()
    wait = list(map(len, plan.parents))
    native_ready = {i for i, count in enumerate(wait) if not count}
    durations = dict.fromkeys(releases, duration) if isinstance(duration, int) else duration
    released = {p: deque() for p in releases}
    incoming = deque(sorted((release, p) for p, ticks in releases.items() for release in ticks))
    done = []
    grants = {p: [] for p in releases}
    held = set()
    now = 0

    def complete(i):
        finished[i] = now
        for successor in plan.children[i]:
            wait[successor] -= 1
            if wait[successor] == 0:
                native_ready.add(successor)

    while native_ready or incoming or done or any(released.values()):
        while incoming and incoming[0][0] <= now:
            tick, p = incoming.popleft()
            released[p].append(tick)
        while done and done[0][0] == now:
            _, i, p = heappop(done)
            if p is None:
                held.difference_update(port_map[i])
                complete(i)
            else:
                held.remove(p)
        for p, span in durations.items():
            if released[p] and p not in held:
                released[p].popleft()
                held.add(p)
                grants[p].append((now, now + span))
                heappush(done, (now + span, -1, p))
        while True:
            available = [i for i in native_ready if not port_map[i].intersection(held)]
            if not available:
                break
            for i in sorted(available):
                used = port_map[i]
                if used.intersection(held):
                    continue
                started[i] = now
                native_ready.remove(i)
                if plan.duration[i]:
                    held.update(used)
                    heappush(done, (now + plan.duration[i], i, None))
                else:
                    complete(i)
        event = [queue[0][0] for queue in (incoming, done) if queue]
        if not event:
            assert not native_ready and not any(released.values()) and all(x is not None for x in finished)
            break
        now = min(event)
    assert all(x is not None for x in finished)
    return started, finished, grants


def audit(plan, port_map, replay, releases, duration, allowances):
    started, finished, grants = replay
    work = defaultdict(int)
    for i, used in enumerate(port_map):
        for p in used:
            work[p] += plan.duration[i]
    if isinstance(plan.cal, GradientControl):
        plan.cal.trace_native_chain = not any(grants.values())
    plan.cal.audit(started, finished, work)
    delays = {}
    durations = dict.fromkeys(releases, duration) if isinstance(duration, int) else duration
    for p in releases:
        native = [(started[i], finished[i]) for i, used in enumerate(port_map) if p in used]
        windows = sorted(grants[p] + native)
        assert all(end <= lo for (_, end), (lo, _) in zip(windows, windows[1:]))
        delays[p] = max((lo - release for release, (lo, _) in zip(releases[p], grants[p], strict=True)), default=0)
        assert all(release <= lo <= release + allowances[p] and hi - lo == durations[p]
                   for release, (lo, hi) in zip(releases[p], grants[p], strict=True))
    joint = merged_intervals(span for spans in grants.values() for span in spans)
    return dict(times=plan.measure(finished), max_wait=delays,
                joint_blocked=sum(hi - lo for lo, hi in joint),
                grants=grants, peak_lhs=getattr(plan.cal, "peak_lhs", None))


def calendars(releases, duration, allowances):
    """Offer fixed local offsets and an interval intersection reservation."""
    def positions(port):
        wait = allowances[port]
        return {"early": 0, "half": wait // 2, "late": wait}

    local = {f"{left}/{right}": {PORTS[0]: x, PORTS[1]: y}
             for (left, x), (right, y) in product(*(positions(port).items() for port in PORTS))}

    def intervals(offsets):
        return {p: [(r + offsets[p], r + offsets[p] + duration) for r in releases[p]] for p in PORTS}

    fixed = {name: intervals(offsets) for name, offsets in local.items()}
    paired = {p: [] for p in PORTS}
    for release in zip(*(releases[p] for p in PORTS)):
        first_common = max(release)
        last_common = min(r + allowances[p] for p, r in zip(PORTS, release, strict=True))
        for p, r in zip(PORTS, release, strict=True):
            # If windows do not intersect, use the closest feasible
            # start on each port to the common target.
            start = first_common if first_common <= last_common else min(first_common, r + allowances[p])
            paired[p].append((start, start + duration))
    if all(releases[p] for p in PORTS):
        fixed["paired"] = paired
    return fixed


def summarize(histories, fallback):
    candidates = []
    for route, policy in product(histories[0]["runs"], histories[0]["runs"][fallback]):
        readings = [case["runs"][route][policy]["times"] for case in histories]
        baseline = [case["runs"][fallback]["priority"]["times"] for case in histories]
        protects = all(all(values[k] <= other[k] for k in other if k != "final")
                       for values, other in zip(readings, baseline, strict=True))
        deltas = [values["final"] - other["final"] for values, other in zip(readings, baseline, strict=True)]
        candidates.append(dict(route=route, policy=policy, protects=protects,
                               worst=max(values["final"] for values in readings), worst_delta=max(deltas),
                               total_delta=sum(deltas), losses=sum(d > 0 for d in deltas)))
    ranking = lambda row: (row["worst"], row["total_delta"], row["route"], row["policy"])
    safe = [row for row in candidates if row["protects"]]
    return dict(candidates=candidates, winner=min(safe, key=ranking),
                best_resident=min((row for row in safe if row["route"] == "result"), key=ranking, default=None),
                best_nonresident=min((row for row in safe if row["route"] != "result"), key=ranking))


def evaluate(plans, fallback):
    port_maps = {key: [ports(plan, i) for i in range(len(plan.parents))] for key, plan in plans.items()}
    waits = [clearance(plan, port_maps[key]) for key, plan in plans.items()]
    allowances = {p: max(row[p] for row in waits) for p in PORTS}
    period = plans[fallback].base["final"] // BURSTS
    out = []
    for share, pattern in product((0, 1, 4), ("result_only", "aligned", "staggered")):
        if share == 0 and pattern != "aligned":
            continue
        duration = period * share // SHARE_DIVISOR
        assert duration + max(allowances.values()) < period
        histories = []
        for phase in range(PHASE_DIVISOR if duration else 1):
            times = [phase * period // PHASE_DIVISOR + i * period for i in range(BURSTS)] if duration else []
            second = [] if pattern == "result_only" else [t + (duration if pattern == "staggered" else 0) for t in times]
            releases = {PORTS[0]: times, PORTS[1]: second}
            reservations = calendars(releases, duration, allowances)
            runs = {}
            for key, plan in plans.items():
                port_map = port_maps[key]
                outputs = {name: reserved_schedule(plan, port_map, grants) for name, grants in reservations.items()}
                outputs["priority"] = priority_schedule(plan, port_map, releases, duration)
                if not duration:
                    assert all(schedule[1] == plan.finish for schedule in outputs.values())
                runs[key] = {name: audit(plan, port_map, replay, releases, duration, allowances)
                             for name, replay in outputs.items()}
            histories.append(dict(phase=phase, releases=releases, runs=runs))
        out.append(dict(share=share, duration=duration, pattern=pattern, histories=histories,
                        summary=summarize(histories, fallback)))
    return dict(period=period, allowances=allowances,
                native={key: plan.base for key, plan in plans.items()}, cases=out)


def controls():
    releases = {"result": [0], "argument": [4]}
    fixed = calendars(releases, 4, {"result": 4, "argument": 4})
    assert fixed["early/early"] == {"result": [(0, 4)], "argument": [(4, 8)]}
    assert fixed["paired"] == {"result": [(4, 8)], "argument": [(4, 8)]}
    independent = merged_intervals(fixed["early/early"]["result"] + fixed["early/early"]["argument"])
    paired = merged_intervals(fixed["paired"]["result"] + fixed["paired"]["argument"])
    assert exclude(0, 4, independent, 0)[0] == 8
    assert exclude(0, 4, paired, 0)[0] == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("gradient", "sana"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    controls()
    plans, _ = gradient(16) if args.cohort == "gradient" else sana()
    fallback = "packed" if args.cohort == "gradient" else "dma"
    args.output.write_text(json.dumps(evaluate(plans, fallback), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
