"""Bound the storage reclaimable before a fixed ingress cut."""

from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Group:
    name: str
    steps: tuple[tuple[int, int], ...]  # (release tick, service ticks)
    parents: tuple[int, ...] = ()
    result_bytes: int = 0


@dataclass(frozen=True)
class Arrival:
    tick: int
    size: int
    readers: tuple[tuple[int, int], ...]  # (group index, required prefix length)


def minimum_cut(groups, arrivals, cut, reserved, unavailable=(), *, capacity=None):
    """Minimize live bytes over relaxed completed prefixes at one intake."""
    children = [[] for _ in groups]
    for i, group in enumerate(groups):
        for parent in group.parents:
            children[parent].append(i)
    active = tuple(item for item in arrivals if item.tick <= cut)
    boundaries = sorted({0, *(release for group in groups for release, _ in group.steps if release < cut)})

    def allowance(start):
        reserved_service = sum(max(0, min(cut, end) - max(start, begin))
                               for begin, end in unavailable)
        return cut - start - reserved_service

    budgets = {start: allowance(start) for start in boundaries}
    best = None
    examined = 0
    fitting = []
    used = Counter()
    done = []

    def visit(i):
        nonlocal best, examined
        if i == len(groups):
            examined += 1
            raw = sum(item.size for item in active
                      if any(done[reader] < count for reader, count in item.readers))
            intermediate = sum(group.result_bytes for j, group in enumerate(groups)
                               if done[j] and any(not done[c] for c in children[j]))
            trial = (reserved + raw + intermediate, tuple(done), raw, intermediate)
            if capacity is not None and trial[0] <= capacity:
                fitting.append(trial[1])
            if best is None or trial < best:
                best = trial
            return
        group = groups[i]
        done.append(0)
        visit(i + 1)
        if all(done[p] == len(groups[p].steps) for p in group.parents):
            work = Counter()
            for n, (release, service) in enumerate(group.steps, start=1):
                if release + service > cut:
                    break
                for start in boundaries:
                    if release >= start:
                        work[start] += service
                if any(used[start] + additional > budgets[start] for start, additional in work.items()):
                    break
                done[i] = n
                used.update(work)
                visit(i + 1)
                used.subtract(work)
        done.pop()

    visit(0)
    assert best is not None
    live, witness, raw, intermediate = best
    result = dict(cut=cut, lower_bytes=live, completed_prefixes=witness, raw_bytes=raw,
                  intermediate_bytes=intermediate, examined=examined)
    if capacity is not None:
        result["fitting_prefixes"] = fitting
    return result


def first_incompatible_cut(cuts, group_count):
    """Check that fitting prefixes can extend those of preceding intake cuts."""
    reachable = [(0,) * group_count]
    for cut in cuts:
        reachable = [prefix for prefix in cut["fitting_prefixes"]
                     if any(all(a <= b for a, b in zip(previous, prefix, strict=True))
                            for previous in reachable)]
        if not reachable:
            return cut["cut"]
    return None
