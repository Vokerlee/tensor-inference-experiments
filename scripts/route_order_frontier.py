"""Exact ordered route search with fixed source releases and finite result credits."""

from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Service:
    release: tuple
    size: tuple
    capacity: int
    matrix: tuple
    receiver: tuple
    result_credits: int
    setup: int
    refill: tuple
    rhs_slots: int
    observation: int = 0


@dataclass(frozen=True)
class Point:
    matrix: int
    returns: tuple
    error: int
    effort: int
    trace: tuple


def source_deadlines(release, size, capacity):
    """Deadline for the next consumption given total already consumed size."""
    arrivals = {}
    for tick, weight in zip(release, size, strict=True):
        arrivals[tick] = arrivals.get(tick, 0) + weight
    ticks = sorted(arrivals)
    totals = []
    for tick in ticks:
        totals.append((totals[-1] if totals else 0) + arrivals[tick])

    @lru_cache(maxsize=None)
    def lookup(consumed):
        index = bisect_right(totals, consumed + capacity)
        return ticks[index] if index < len(ticks) else None

    return lookup


def context_cost(service, resident, last, label):
    new = 1 << label
    miss = service.refill[label] if not resident & new else 0
    setup = service.setup if last is not None and last != label else 0
    return miss + setup, (resident | new) if service.rhs_slots == 2 else new


def boundary_data(group, edges, preserve_labels):
    count = max(group) + 1
    members = [0] * count
    adjacent = [[] for _ in range(count)]
    for i, g in enumerate(group):
        members[g] |= 1 << i
    for (a, b), values in edges.items():
        adjacent[a].append((b, values))
        adjacent[b].append((a, (values[0], values[2], values[1], values[3])))

    @lru_cache(maxsize=None)
    def describe(mask):
        started = tuple(bool(part & mask) for part in members)
        live = tuple(g for g, part in enumerate(members) if started[g] and (
            preserve_labels or part & mask != part or any(not started[h] for h, _ in adjacent[g])))
        return started, live

    return adjacent, describe


def group_ready(group, release, delay):
    ready = {}
    for g, tick in zip(group, release, strict=True):
        ready[g] = max(ready.get(g, 0), tick + delay)
    return ready


def admit(points, new):
    key = (new.matrix, *new.returns, new.error, new.effort)
    survivors = []
    for previous in points:
        previous_key = (previous.matrix, *previous.returns, previous.error, previous.effort)
        if all(a <= b for a, b in zip(previous_key, key, strict=True)):
            return
        if not all(a <= b for a, b in zip(key, previous_key, strict=True)):
            survivors.append(previous)
    points[:] = (*survivors, new)


def frontier(points):
    """Keep distinct output time, squared error, and declared effort triplets."""
    found = {}
    for point in points:
        coordinate = (point.returns[-1], point.error, point.effort)
        if coordinate not in found:
            found[coordinate] = point
    survivors = []
    for item in sorted(found):
        if not any(all(a <= b for a, b in zip(other, item, strict=True)) for other in survivors):
            survivors.append(item)
    return tuple((key, found[key].trace) for key in survivors)


def solve(group, predecessors, service, unary, edges, *, preserve_labels=False):
    """Search legal issue orders and route labels while retaining the live boundary."""
    n = len(group)
    all_issued = (1 << n) - 1
    adjacent, boundary = boundary_data(group, edges, preserve_labels)
    ready = group_ready(group, service.release, service.observation)
    consume_by = source_deadlines(service.release, service.size, service.capacity)
    levels = {0: {((), None, 0): [Point(0, (), 0, 0, ())]}}
    attempted, max_labels, peak_points, masks = 0, 0, 1, 0
    for step in range(n):
        later = {}
        for issued, states in levels.items():
            masks += 1
            started, live = boundary(issued)
            max_labels = max(max_labels, len(live))
            consumed = sum(service.size[i] for i in range(n) if issued & (1 << i))
            deadline = consume_by(consumed)
            candidates = [i for i in range(n) if not issued & (1 << i) and predecessors[i] & ~issued == 0]
            for (labels, last, resident), points in states.items():
                known = dict(zip(live, labels, strict=True))
                for i in candidates:
                    g = group[i]
                    target = issued | (1 << i)
                    _, next_live = boundary(target)
                    choices = (known[g],) if started[g] else (0, 1)
                    for label in choices:
                        pending = known if started[g] else {**known, g: label}
                        local = 0
                        if not started[g]:
                            local = unary[g][label] + sum(values[2 * label + known[h]]
                                                          for h, values in adjacent[g] if started[h])
                        added, next_rhs = context_cost(service, resident, last, label)
                        next_key = tuple(pending[v] for v in next_live), label, next_rhs
                        for point in points:
                            attempted += 1
                            credit = point.returns[0] if step >= service.result_credits else 0
                            start = max(max(point.matrix, ready[g]) + added, credit)
                            if deadline is not None and start > deadline:
                                continue
                            end = start + service.matrix[label]
                            vector = max(end, point.returns[-1] if point.returns else 0) + service.receiver[label]
                            tail = (*point.returns, vector)[-service.result_credits:]
                            trace = point.trace + ((i, label),)
                            effort = point.effort + added + service.matrix[label] + service.receiver[label]
                            row = later.setdefault(target, {}).setdefault(next_key, [])
                            admit(row, Point(end, tail, point.error + local, effort, trace))
        levels = later
        peak_points = max(peak_points, sum(len(row) for state in levels.values() for row in state.values()))
    complete = levels.get(all_issued, {})
    result = dict(attempted=attempted, max_labels=max_labels, peak_points=peak_points, masks=masks)
    if preserve_labels:
        catalog = {}
        for (labels, _, _), row in complete.items():
            catalog.setdefault(labels, []).extend(row)
        result["catalog"] = {labels: frontier(points) for labels, points in catalog.items()}
    else:
        result["frontier"] = frontier(p for row in complete.values() for p in row)
    return result
