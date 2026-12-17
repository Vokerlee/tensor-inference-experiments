"""Exact ordered route search with fixed source releases and finite result credits."""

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
    result_sizes: tuple = (1, 1)
    rhs_sizes: tuple = (0, 0)
    rhs_capacity: int | None = None
    inverse_adds: tuple = (0, 0)
    account_resources: bool = False
    footprints: tuple = ()
    rhs_initial: int = 0


@dataclass(frozen=True)
class Point:
    matrix: int
    returns: tuple
    error: int
    effort: int
    trace: tuple
    resources: tuple = ()


@lru_cache(maxsize=128)
def source_deadlines(release, size, capacity, footprints):
    """Latest next issue for a shared footprint, independent of result and RHS service."""
    records = footprints or tuple((tick, 1 << i, weight)
                                  for i, (tick, weight) in enumerate(zip(release, size, strict=True)))
    records = tuple(sorted(records))

    @lru_cache(maxsize=None)
    def lookup(issued):
        live = 0
        for tick, users, weight in records:
            if users & ~issued:
                live += weight
                if live > capacity:
                    return tick
        return None

    return lookup


def context_cost(service, resident, last, label):
    new = 1 << label
    missing = not resident & new
    changed = last is not None and last != label
    miss = service.refill[label] if missing else 0
    setup = service.setup if changed else 0
    updated = (resident | new) if service.rhs_slots == 2 else new
    if service.rhs_capacity is not None:
        if service.rhs_sizes[label] > service.rhs_capacity:
            # Oversized layouts stream, without retained whole-layout banks.
            updated = 0
        elif sum(service.rhs_sizes[j] for j in range(2) if updated & (1 << j)) > service.rhs_capacity:
            updated = new
    return miss + setup, updated, missing, changed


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


def releases_by(events, tick):
    return sum(weight for end, weight in events if end > tick)


def credit_ready(events, tick, capacity, demand):
    for release in (tick, *(end for end, _ in events if end > tick)):
        if releases_by(events, release) + demand <= capacity:
            return release
    raise AssertionError("an accepted demand exceeds total result capacity")


def dominates(first, second):
    if first.matrix > second.matrix or first.error > second.error or first.effort > second.effort:
        return False
    if any(a > b for a, b in zip(first.resources, second.resources, strict=True)):
        return False
    boundaries = {second.matrix}
    boundaries.update(t for t, _ in first.returns + second.returns if t > second.matrix)
    return all(releases_by(first.returns, tick) <= releases_by(second.returns, tick) for tick in boundaries)


def admit(points, new):
    survivors = []
    for previous in points:
        if dominates(previous, new):
            return
        if not dominates(new, previous):
            survivors.append(previous)
    points[:] = (*survivors, new)


def frontier(points):
    """Keep distinct output time, squared error, and declared effort triplets."""
    found = {}
    for point in points:
        finish = point.returns[-1][0] if point.returns else point.matrix
        coordinate = (finish, point.error, point.effort, *point.resources)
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
    consume_by = source_deadlines(service.release, service.size, service.capacity, service.footprints)
    empty_resources = (0, 0, 0, 0) if service.account_resources else ()
    levels = {0: {((), None, service.rhs_initial): [Point(0, (), 0, 0, (), empty_resources)]}}
    attempted, max_labels, peak_points, masks = 0, 0, 1, 0
    for _ in range(n):
        later = {}
        for issued, states in levels.items():
            masks += 1
            started, live = boundary(issued)
            max_labels = max(max_labels, len(live))
            deadline = consume_by(issued)
            candidates = [i for i in range(n) if not issued & (1 << i) and predecessors[i] & ~issued == 0]
            for (labels, last, resident), points in states.items():
                known = dict(zip(live, labels, strict=True))
                for i in candidates:
                    g = group[i]
                    target = issued | (1 << i)
                    _, next_live = boundary(target)
                    choices = (known[g],) if started[g] else (0, 1)
                    for label in choices:
                        demand = service.result_sizes[label]
                        if demand > service.result_credits:
                            continue
                        pending = known if started[g] else {**known, g: label}
                        local = 0
                        if not started[g]:
                            local = unary[g][label] + sum(values[2 * label + known[h]]
                                                          for h, values in adjacent[g] if started[h])
                        added, next_rhs, missing, changed = context_cost(service, resident, last, label)
                        resources = (service.matrix[label], service.rhs_sizes[label] if missing else 0,
                                     service.inverse_adds[label], int(changed))
                        next_key = tuple(pending[v] for v in next_live), label, next_rhs
                        for point in points:
                            attempted += 1
                            earliest = max(point.matrix, ready[g]) + added
                            start = credit_ready(point.returns, earliest, service.result_credits, demand)
                            if deadline is not None and start > deadline:
                                continue
                            end = start + service.matrix[label]
                            recent = point.returns[-1][0] if point.returns else point.matrix
                            vector = max(end, recent) + service.receiver[label]
                            tail = tuple((time, weight) for time, weight in (*point.returns, (vector, demand))
                                         if time > end)
                            trace = point.trace + ((i, label),)
                            effort = point.effort + added + service.matrix[label] + service.receiver[label]
                            row = later.setdefault(target, {}).setdefault(next_key, [])
                            total = tuple(a + b for a, b in zip(point.resources, resources)) if point.resources else ()
                            admit(row, Point(end, tail, point.error + local, effort, trace, total))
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
