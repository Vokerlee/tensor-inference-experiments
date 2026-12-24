"""Audit the minimum-cut region by assigning live records to physical slots."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict, replace
from itertools import combinations, combinations_with_replacement, permutations, product
import json
from pathlib import Path
from random import Random

from temporal_store_roles import Trace, Window, common_split, region


def layouts(trace, capacity, frame):
    live = [i for i, (start, end) in enumerate(trace.intervals) if start <= frame < end]
    for slots in permutations(range(capacity), len(live)):
        positions = [-1] * len(trace.intervals)
        for job, slot in zip(live, slots, strict=True):
            positions[job] = slot
        for args in range(capacity + 1):
            used = sum(slot < args for slot in slots)
            if (used + trace.inputs[frame] <= args
                    and len(live) - used + trace.partials[frame] <= capacity - args):
                yield args, tuple(positions)


def transition(old, new, window):
    a, left = old
    b, right = new
    changed = a - b
    if not 0 <= changed <= window.switches:
        return False
    forward = changed if window.shared else 0
    reverse = 0
    for before, after in zip(left, right, strict=True):
        if min(before, after) < 0:
            continue
        if before < a and after >= b:
            reverse += 1
        elif before >= a and after < b:
            forward += 1
        elif before != after:
            return False
    return forward <= window.to_args and reverse <= window.to_results


def direct(trace, capacity):
    # Sort physical slots by switch time, last changes first. Every
    # monotone sequence can be relabeled this way once for the whole trace.
    # Per state, an equally placed history with fewer initial A slots is
    # legal for every design that allowed a larger initial count.
    states = {start: start[0] for start in layouts(trace, capacity, 0)}
    for t, window in enumerate(trace.windows, 1):
        next_states = {}
        for new in layouts(trace, capacity, t):
            for old, first in states.items():
                if first < next_states.get(new, capacity + 1) and transition(old, new, window):
                    next_states[new] = first
        states = next_states
    return {(a, f) for a in range(capacity + 1) for f in range(a + 1)
            if any(first <= a and a - f <= end for (end, _), first in states.items())}


def verify(trace, capacity, counters, samples):
    answer = direct(trace, capacity)
    rule = region(trace, capacity)
    accepted = set() if rule is None else {
        (a, f) for a in range(capacity + 1) for f in range(a + 1) if rule.accepts(a, f)
    }
    if accepted != answer:
        raise AssertionError((trace, capacity, rule, accepted, answer))
    counters["traces"] += 1
    counters["physical_pairs"] += (capacity + 1) * (capacity + 2) // 2
    counters["admitted"] += len(answer)
    if not answer:
        counters["impossible"] += 1
    elif min(f for _, f in answer):
        counters["require_flexible"] += 1
        if rule.minimum_flexible > rule.minimum_args - rule.maximum_dedicated_args:
            counters["interior_dominates"] += 1
            samples.setdefault("interior", example(trace, capacity, rule))
    else:
        counters["static_possible"] += 1
    return rule, answer


def example(trace, capacity, rule):
    return {"trace": asdict(trace), "capacity": capacity, "region": rule}


def exhaustive(samples):
    counters = Counter()
    capacity = 2
    windows = (Window(0, 0, 0), Window(1, 0, 0), Window(0, 1, 0),
               Window(0, 0, 1), Window(1, 1, 1), Window(1, 1, 1, True))
    intervals = tuple(combinations(range(4), 2))
    for n in range(3):
        for jobs in combinations_with_replacement(intervals, n):
            profiles = []
            for t in range(3):
                free = capacity - sum(l <= t < r for l, r in jobs)
                profiles.append([(x, z) for x in range(free + 1) for z in range(free + 1 - x)])
            for demand in product(*profiles):
                x, z = zip(*demand, strict=True)
                for schedule in product(windows, repeat=2):
                    verify(Trace(x, z, jobs, schedule), capacity, counters, samples)
    return dict(counters)


def random_case(rng, capacity):
    length = rng.randint(3, 7)
    jobs = []
    remaining = [capacity] * length
    for _ in range(rng.randint(1, 2 * capacity)):
        start, end = sorted(rng.sample(range(length + 1), 2))
        if min(remaining[start:end]):
            jobs.append((start, end))
            for t in range(start, end):
                remaining[t] -= 1
    x = tuple(rng.randint(0, h) for h in remaining)
    z = tuple(rng.randint(0, h - a) for h, a in zip(remaining, x, strict=True))
    windows = tuple(Window(rng.randrange(3), rng.randrange(3), rng.randrange(3),
                           bool(rng.randrange(2))) for _ in range(length - 1))
    return Trace(x, z, tuple(jobs), windows)


def randomized(samples):
    rng = Random(1073)
    counters = Counter()
    for capacity in (3, 4):
        for _ in range(3000):
            trace = random_case(rng, capacity)
            rule, answer = verify(trace, capacity, counters, samples)
            if not answer or not trace.intervals:
                continue
            shared = replace(trace, windows=tuple(w._replace(shared=True) for w in trace.windows))
            alternate, control = verify(shared, capacity, counters, samples)
            assert control <= answer
            if not control:
                counters["sharing_excludes_all"] += 1
                samples.setdefault("port", [example(trace, capacity, rule),
                                            example(shared, capacity, alternate)])
    return dict(counters)


def portfolios():
    rng = Random(128)
    tested = impossible = 0
    for _ in range(400):
        capacity = 3
        groups = [[random_case(rng, capacity) for _ in range(3)] for _ in range(3)]
        menus = [[r for trace in group if (r := region(trace, capacity)) is not None]
                 for group in groups]
        admission = [set().union(*(direct(t, capacity) for t in group)) for group in groups]
        physical = set.intersection(*admission)
        optimum = min(((f, a) for a, f in physical), default=None)
        planned = common_split(menus, capacity)
        if planned is not None:
            f, a, choices = planned
            assert all(menu[idx].accepts(a, f) for menu, idx in zip(menus, choices, strict=True))
        assert optimum == (planned[:2] if planned else None)
        tested += 1
        impossible += int(not physical)
    return {"tested": tested, "impossible": impossible}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    samples = {}
    report = {"exhaustive": exhaustive(samples), "seeded": randomized(samples),
              "menus": portfolios(), "examples": samples}
    print(report["exhaustive"], report["seeded"], report["menus"])
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
