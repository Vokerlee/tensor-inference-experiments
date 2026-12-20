"""Transfer the resumable-grant test to ConvNeXt's FC2 and gradient results."""

import argparse
from bisect import bisect_left, bisect_right
from hashlib import sha256
import json
from pathlib import Path

from result_port_arrival_phase import GRADIENT, GRADIENT_HANDOFF, STREAMED, gradient
from result_port_burst_contract import audit as audit_native


SETUP = 2
PAYLOADS = (34, 138)
PHASES = ("early_fc2", "before_late_read", "near_first")


def replay(plan, reserve):
    ready = [0] * len(plan.parents)
    started = ready.copy()
    for i in plan.order:
        start = max((ready[p] for p in plan.parents[i]), default=0)
        started[i] = max(start, reserve.get(i, 0))
        ready[i] = started[i] + plan.duration[i]
    return started, ready


def impact(plan, base, successor, end):
    return {key: max(value, end + plan.tails[key][successor])
            if successor is not None and plan.tails[key][successor] is not None else value
            for key, value in base.items()}


def reservations(plan, release, deadline, chunks):
    first = bisect_left(plan.result_starts, release)
    last = bisect_right(plan.result_ends, deadline - sum(chunks))
    for pos in range(first, last + 1):
        previous = plan.result_ends[pos - 1] if pos else 0
        start = max(release, previous)
        end = start + chunks[0]
        if end > deadline - sum(chunks[1:]):
            continue
        i = plan.result[pos] if pos < len(plan.result) else None
        values = impact(plan, plan.base, i, end)
        if len(chunks) == 1:
            yield dict(**values, grants=[(pos, start, end)])
            continue
        shifted = plan.retime(i, end)
        stops = [shifted[j] for j in plan.result]
        last_split = bisect_right(stops, deadline - chunks[1])
        for pos2 in range(pos, last_split + 1):
            start2 = max(end, stops[pos2 - 1] if pos2 else 0)
            end2 = start2 + chunks[1]
            if end2 > deadline:
                continue
            j = plan.result[pos2] if pos2 < len(plan.result) else None
            yield dict(**impact(plan, values, j, end2), grants=[(pos, start, end), (pos2, start2, end2)])


def verify(plan, chosen, release, deadline, chunks):
    bounds = {}
    for pos, _, end in chosen["grants"]:
        if pos < len(plan.result):
            bounds[plan.result[pos]] = end
    starts, ends = replay(plan, bounds)
    assert all(chosen[key] == value for key, value in plan.measure(ends).items())
    assert [b - a for _, a, b in chosen["grants"]] == list(chunks)
    assert all(release <= a < b <= deadline for _, a, b in chosen["grants"])
    grants = [(a, b) for _, a, b in chosen["grants"]]
    for pos, start, _ in chosen["grants"]:
        assert not pos or ends[plan.result[pos - 1]] <= start
    # Reuse the lease and address audit with our separately enforced
    # completion contract. The grants have distinct lengths only if
    # the caller provides unequal chunks, which this test does not.
    assert len(set(chunks)) == 1
    audit_native(plan, starts, ends, grants, [a for a, _ in grants], 0, chunks[0])


def pick(plan, release, deadline, chunks, target):
    total = keep = 0
    best = None
    for candidate in reservations(plan, release, deadline, chunks):
        total += 1
        keep += all(candidate[k] <= v for k, v in plan.base.items())
        if candidate["first"] <= target:
            score = candidate["final"], candidate["first"], candidate["grants"][-1][2]
            if best is None or score < best[0]:
                best = score, candidate
    if best is not None:
        verify(plan, best[1], release, deadline, chunks)
    return dict(candidates=total, nominal_preserving=keep, best=None if best is None else best[1])


def idle_screen(plan, release, deadline, chunks):
    """Check whether preserving every original native timestamp suffices."""
    cursor = release
    next_chunk = 0
    for start, end in zip([*plan.result_starts, deadline], [*plan.result_ends, deadline], strict=True):
        if end <= release:
            continue
        while next_chunk < len(chunks) and cursor + chunks[next_chunk] <= min(start, deadline):
            cursor += chunks[next_chunk]
            next_chunk += 1
        cursor = max(cursor, end)
        if cursor >= deadline:
            break
    return next_chunk == len(chunks)


def run(bridge, cohort):
    plans, milestones = gradient(bridge, cohort=cohort)
    packet_wait = max(plan.duration[i] for plan in plans.values() for i in plan.result)
    cases = []
    for phase in PHASES:
        release = milestones[phase]
        for payload in PAYLOADS:
            whole = (payload + SETUP,)
            split = (payload // 2 + SETUP,) * 2
            deadline = release + payload + SETUP + packet_wait
            raw_target = pick(plans["packed"], release, deadline, whole, float("inf"))["best"]
            assert raw_target is not None
            targets = raw_target["first"]
            routes = {}
            for name, plan in plans.items():
                profiles = {}
                for key, chunks in (("whole", whole), ("split", split)):
                    forecast = idle_screen(plan, release, deadline, chunks)
                    result = pick(plan, release, deadline, chunks, targets)
                    assert not forecast or result["nominal_preserving"]
                    profiles[key] = dict(idle_screen=forecast, **result)
                routes[name] = profiles
            preferred = {}
            for key in ("whole", "split"):
                feasible = [(profile[key]["best"], mode) for mode, profile in routes.items()
                            if profile[key]["best"] is not None]
                preferred[key] = min(feasible, key=lambda x: (x[0]["final"], x[0]["first"], x[1]),
                                     default=None)
            cases.append(dict(phase=phase, release=release, deadline=deadline, ticks=payload,
                              protected_first=targets, routes=routes, preferred=preferred))
    sources = (GRADIENT, GRADIENT_HANDOFF, STREAMED)
    return dict(bridge=bridge, cohort=cohort, setup=SETUP, wait=packet_wait, cases=cases,
                base={mode: plan.base for mode, plan in plans.items()},
                hashes={p.parent.name: sha256(p.read_bytes()).hexdigest() for p in sources})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge", type=int, choices=(10, 16), required=True)
    parser.add_argument("--cohort", choices=("primary", "independent"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.bridge, args.cohort), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
