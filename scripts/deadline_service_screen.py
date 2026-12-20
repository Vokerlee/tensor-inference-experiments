"""Necessary feasibility checks for distinct graph deadlines and shared ports."""

from bisect import bisect_right
from collections import defaultdict


def anchors(values, count):
    ordered = sorted(set(values))
    if len(ordered) <= count:
        return ordered
    return [ordered[i * (len(ordered) - 1) // (count - 1)] for i in range(count)]


def bounds(tasks, targets, finish):
    earliest = []
    latest = [finish] * len(tasks)
    for i, (_, duration, _, inputs) in enumerate(tasks):
        assert all(j < i for j in inputs)
        earliest.append(max((earliest[j] + tasks[j][1] for j in inputs), default=0))
    for node, deadline in targets.items():
        latest[node] = min(latest[node], deadline)
    for i in reversed(range(len(tasks))):
        for j in tasks[i][3]:
            latest[j] = min(latest[j], latest[i] - tasks[i][1])
    return earliest, latest


def contained_windows(ports):
    for port, jobs in ports.items():
        cuts = anchors((r for _, r, _, _ in jobs), 17)
        by_end = sorted(jobs, key=lambda x: x[2])
        for a in cuts:
            work = 0
            for _, r, d, p in by_end:
                if r >= a:
                    work += p
                    if work > d - a:
                        return dict(kind="contained", port=port, window=[a, d], demand=work)
    return None


def overlap(a, b, start, duration):
    return max(0, min(b, start + duration) - max(a, start))


def clipped_windows(ports, cuts):
    for port, jobs in ports.items():
        left = sorted(set(cuts) | set(anchors((j[1] for j in jobs), 5)))
        right = sorted(set(cuts) | set(anchors((j[2] for j in jobs), 5)))
        for a in left:
            for b in right:
                if a >= b:
                    continue
                preemptive_work = 0
                nonpreemptive_work = 0
                for _, r, d, p in jobs:
                    if d <= a or r >= b:
                        continue
                    compulsory = max(0, p - max(0, a - r) - max(0, d - b))
                    preemptive_work += compulsory
                    # Overlap versus start has a single maximum plateau
                    # and no internal minimum on [r, d-p].
                    nonpreemptive_work += min(overlap(a, b, r, p), overlap(a, b, d - p, p))
                if preemptive_work > b - a:
                    return dict(kind="clipped", port=port, window=[a, b], demand=preemptive_work)
                if nonpreemptive_work > b - a:
                    return dict(kind="contiguous", port=port, window=[a, b],
                                demand=nonpreemptive_work, fractional=preemptive_work)
    return None


def compulsory_cores(ports, task_ports, earliest, latest, tasks):
    occupancies = {}
    for port, jobs in ports.items():
        spans = sorted((d - p, r + p, i) for i, r, d, p in jobs if d - p < r + p)
        for (_, end, first), (begin, _, second) in zip(spans, spans[1:]):
            if end > begin:
                return dict(kind="core_conflict", port=port, tasks=[first, second])
        occupancies[port] = spans, [end for _, end, _ in spans]
    for i, resources in enumerate(task_ports):
        duration = tasks[i][1]
        if not duration:
            continue
        start = earliest[i]
        last = latest[i] - duration
        while start <= last:
            jump = start
            for port in resources:
                spans, ends = occupancies[port]
                idx = bisect_right(ends, start)
                if idx < len(spans) and spans[idx][2] == i:
                    idx += 1
                if idx < len(spans) and spans[idx][0] < start + duration:
                    jump = max(jump, spans[idx][1])
            if jump == start:
                break
            start = jump
        else:
            return dict(kind="no_common_slot", task=i, ports=resources, earliest=start, latest=last)
    return None


def screen(tasks, exclusive, targets, finish):
    earliest, latest = bounds(tasks, targets, finish)
    ports = defaultdict(list)
    task_ports = []
    for i, (resource, duration, name, _) in enumerate(tasks):
        r, d = earliest[i], latest[i]
        if r + duration > d:
            return dict(kind="chain", task=i, name=name, ready=r, deadline=d, duration=duration)
        resources = tuple(sorted({resource, *exclusive.get(i, ())}))
        task_ports.append(resources)
        if duration:
            for port in resources:
                ports[port].append((i, r, d, duration))
    if not ports:
        return None
    # Retain the contained-work reference. Try contiguous occupancy and
    # simultaneous-port exclusion only on unresolved candidates.
    reason = contained_windows(ports)
    if reason is None:
        reason = clipped_windows(ports, [0, finish, *targets.values()])
    if reason is None:
        reason = compulsory_cores(ports, task_ports, earliest, latest, tasks)
    return reason
