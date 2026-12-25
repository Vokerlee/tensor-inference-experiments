"""Direct calendar, read and memory checks for one-pass activation encoding."""

import argparse
from collections import Counter
from itertools import combinations, combinations_with_replacement, permutations, product

import json
from pathlib import Path

from activation_replay import stream_plan


def ensure(ok, *data):
    if not ok:
        raise AssertionError(data)


def brute_force(slots, order, modes):
    """Enumerate read choices and every pairing of disjoint omissions.

    Only used for small calendars with full slot rank. A failed full-rank
    assignment and a failure of the joint test are distinguished.
    """
    omissions = set()
    for chosen in product(*slots):
        if len(set(chosen)) == len(slots):
            omissions.add(tuple(sorted(set(order).difference(chosen))))
    if not omissions:
        return None

    times = {i: p + 1 for p, i in enumerate(order)}
    best = None
    worst_peak_advance = 0
    schedules = 0
    for missing in combinations(sorted(omissions), modes):
        if len(set().union(*missing)) != sum(map(len, missing)):
            continue
        # The first order merely names cells. Each subsequent request can
        # permute the positions of its missing packets independently.
        for others in product(*(permutations(row) for row in missing[1:])):
            schedules += 1
            starts = [min(times[i] for i in group) for group in zip(missing[0], *others)]
            counts = tuple(sum(t <= p for t in starts) for p in range(len(order) + 1))
            if best is None:
                best = counts
            best = tuple(map(min, best, counts))
            worst_peak_advance = max(worst_peak_advance, sum(counts))
    return best, schedules, worst_peak_advance


def check_witness(plan, order, slots, modes):
    """Check group causality, slot legality and the reads feeding each cell."""
    active = set()
    by_packet = {}
    for j, group in enumerate(plan.groups):
        ensure(len(group) == modes, group)
        for i in group:
            ensure(i not in by_packet, plan)
            by_packet[i] = j
    observed = [0]
    for i in order:
        if i in by_packet:
            active.add(by_packet[i])
        observed.append(len(active))
    ensure(tuple(observed) == plan.cells, observed, plan)
    ensure(len(plan.reads) == modes, plan)
    for r, reads in enumerate(plan.reads):
        ensure(len(reads) == len(slots), plan)
        seen = set()
        for i, slot in zip(reads, slots):
            if i is not None:
                ensure(i in slot and i not in seen, plan, slot)
                seen.add(i)
        ensure(set(order).difference(seen) == {g[r] for g in plan.groups}, plan)


def interval_calendars(n, reads, modes):
    """All multisets of nonempty interval neighborhoods for this geometry."""
    neighborhoods = [tuple(range(i, j)) for i in range(n) for j in range(i + 1, n + 1)]
    order = tuple(range(0, n, 2)) + tuple(range(1, n, 2))
    outcome = Counter()
    for slots in combinations_with_replacement(neighborhoods, reads):
        reference = brute_force(slots, order, modes)
        if reference is None:
            outcome["rank_too_small"] += 1
            continue
        expected, schedules, worst = reference
        plan = stream_plan(order, slots, modes)
        if expected is None:
            ensure(plan.obstructed, slots, plan)
            subset = set(plan.obstructed)
            neighbors = sum(bool(subset.intersection(slot)) for slot in slots)
            ensure(modes * neighbors < (modes - 1) * len(subset), plan, slots)
            outcome["impossible"] += 1
            continue
        check_witness(plan, order, slots, modes)
        ensure(plan.cells == expected, order, slots, plan.cells, expected)
        outcome["attained"] += 1
        outcome["read_sets_and_pairings"] += schedules
        outcome["different_prefix_costs"] += worst > sum(expected)
    return dict(outcome)


def two_paths():
    """Two disconnected paths give different prefix requirements at equal peak."""
    order = (0, 1, 2, 3, 4, 5)
    other_order = (0, 3, 4, 1, 2, 5)
    slots = ((0, 1), (1, 2), (3, 4), (4, 5))
    views = ((0, 0, 1), (0, 1, 1))
    # First two raw packets in one component: the third packet alone
    # cannot supply both omissions. Interleaving delays the first write.
    plan = stream_plan(order, slots, len(views))
    check_witness(plan, order, slots, len(views))
    ensure(plan.cells == (0, 0, 1, 1, 1, 2, 2), plan)
    other = stream_plan(other_order, slots, len(views))
    check_witness(other, other_order, slots, len(views))
    ensure(other.cells == (0, 0, 0, 1, 1, 2, 2), other)
    # Label 0 of each view is represented by raw value 0, label 1 by 2.
    for raw in product(range(3), repeat=len(order)):
        cells = [0] * len(plan.groups)
        for i in order:
            for j, group in enumerate(plan.groups):
                if i in group:
                    cells[j] ^= views[group.index(i)][raw[i]]
        for r, reads in enumerate(plan.reads):
            answers = [None] * len(order)
            acc = cells.copy()
            for i in reads:
                answers[i] = views[r][raw[i]]
                for j, group in enumerate(plan.groups):
                    if i in group:
                        acc[j] ^= views[group.index(i)][raw[i]]
            for j, group in enumerate(plan.groups):
                answers[group[r]] = acc[j]
            ensure(answers == [views[r][x] for x in raw], raw, answers)
    return dict(order=order, cells=plan.cells, groups=plan.groups,
                interleaved_order=other_order, interleaved_cells=other.cells,
                reads=plan.reads, inputs=3 ** len(order), requests=len(views))


def verify_prefixes():
    cases = ((4, 2, 2), (5, 3, 2), (6, 4, 2), (6, 4, 3), (6, 3, 2))
    return {
        "intervals": {
            f"{n}_packets_{reads}_slots_{modes}_views": interval_calendars(n, reads, modes)
            for n, reads, modes in cases
        },
        "two_paths": two_paths(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(verify_prefixes(), indent=2, sort_keys=True) + "\n")
