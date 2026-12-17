"""Synthesize local reductions under a finite return and exactness contract."""

from dataclasses import dataclass

from dyadic_reduction_exactness import ExtremalSubsets
from dyadic_suffix_congruence import admissible_totals


def summarize(vectors):
    return tuple(ExtremalSubsets.observe(lane) for lane in zip(*vectors, strict=True))


def accepts(summary, precision):
    return all(lane.required_precision()[0] <= precision for lane in summary)


def extend(summary, atoms):
    return tuple(left.merge(right) for left, right in zip(summary, atoms, strict=True))


def key(summary):
    return tuple((s.positive, s.negative, tuple(sorted(s.minima.items()))) for s in summary)


@dataclass(frozen=True)
class Group:
    stop: int
    release: int
    expiration: int
    duration: int
    total: tuple


@dataclass(frozen=True)
class Schedule:
    commit: int
    returned: int
    stops: tuple

    def append(self, group, link, not_before=0):
        start = max(self.commit, group.release, not_before)
        if start >= group.expiration:
            return None
        commit = max(start + group.duration, self.returned)
        return Schedule(commit, commit + link, (*self.stops, group.stop))


def dominates(first, second):
    return first.returned <= second.returned and len(first.stops) <= len(second.stops)


def offer(records, candidate):
    summary, state = candidate
    if any(dominates(previous, state) for _, previous in records):
        return False
    records[:] = [record for record in records if not dominates(state, record[1])]
    records.append((summary, state))
    return True


def suffix_totals(vectors):
    suffix = [tuple(0 for _ in vectors[0])]
    for row in reversed(vectors):
        suffix.append(tuple(a + b for a, b in zip(row, suffix[-1], strict=True)))
    return tuple(summarize((vector,)) for vector in reversed(suffix))


def build_groups(vectors, releases, expirations, barriers, length, local_bits, add_ticks):
    """Stop at a mandatory cut and keep values live until local launch."""
    groups = []
    clear = summarize((tuple(0 for _ in vectors[0]),))
    for start in range(len(vectors)):
        candidates = []
        moments = clear
        total = [0] * len(vectors[0])
        release = releases[start]
        expiration = expirations[start]
        stop_limit = min(start + length, len(vectors))
        for end in range(start, stop_limit):
            if end != start and end in barriers:
                break
            release = max(release, releases[end])
            expiration = min(expiration, expirations[end])
            if release >= expiration:
                break
            moments = extend(moments, summarize((vectors[end],)))
            if not accepts(moments, local_bits):
                break
            total = [s + value for s, value in zip(total, vectors[end], strict=True)]
            duration = 1 + add_ticks * (end - start)
            candidates.append(Group(end + 1, release, expiration, duration, summarize((total,))))
        groups.append(tuple(candidates))
    return groups


def synthesize(vectors, groups, outer_bits, link, deadline=None, prune_suffix=True):
    """Return exact nondominated completion times and numbers of returns."""
    suffix = suffix_totals(vectors)
    if not accepts(suffix[0], outer_bits):
        return (), {"whole_sum": 1}
    already_exact = accepts(summarize(vectors), outer_bits)
    root = None if already_exact else suffix[-1]
    states = [{key(root) if root is not None else (): [(root, Schedule(0, 0, ()))]}]
    states.extend({} for _ in vectors)
    checks = {"whole_sum": 0, "entries": 0, "source_window": 0, "deadline": 0,
              "outer_prefix": 0, "suffix_collapse": 0, "dominated": 0, "trivial_outer": int(already_exact)}
    for index, edges in enumerate(groups):
        for records in states[index].values():
            for summary, schedule in records:
                for group in edges:
                    checks["entries"] += 1
                    next_schedule = schedule.append(group, link)
                    if next_schedule is None:
                        checks["source_window"] += 1
                        continue
                    if deadline is not None and next_schedule.returned > deadline:
                        checks["deadline"] += 1
                        continue
                    next_summary = None
                    if summary is not None:
                        next_summary = extend(summary, group.total)
                        if not accepts(next_summary, outer_bits):
                            checks["outer_prefix"] += 1
                            continue
                        if prune_suffix and not accepts(extend(next_summary, suffix[group.stop]), outer_bits):
                            checks["suffix_collapse"] += 1
                            continue
                    signature = key(next_summary) if next_summary is not None else ()
                    selected = states[group.stop].setdefault(signature, [])
                    if not offer(selected, (next_summary, next_schedule)):
                        checks["dominated"] += 1
        states[index].clear()
    frontier = []
    for records in states[-1].values():
        for candidate in records:
            offer(frontier, candidate)
    return tuple(sorted((state for _, state in frontier), key=lambda s: (s.returned, len(s.stops)))), checks


def farthest(groups, link, deadline=None):
    """Use only the current prefix and its furthest currently viable legal edge."""
    state = Schedule(0, 0, ())
    start = 0
    while start < len(groups):
        for group in reversed(groups[start]):
            candidate = state.append(group, link)
            if candidate is not None and (deadline is None or candidate.returned <= deadline):
                start, state = group.stop, candidate
                break
        else:
            return None
    return state


def observed_greedy(groups, releases, expirations, lanes, outer_bits, link, hold, deadline=None,
                    enclosures=None):
    """Select from arrived operands after a fixed wait, then enforce prefix exactness."""
    state = Schedule(0, 0, ())
    summary = summarize(((0,) * lanes,))
    start = rejected = 0
    while start < len(groups):
        ready = max(state.commit, releases[start])
        now = min(ready + hold, expirations[start] - 1)
        if now < ready:
            return None, len(state.stops), rejected
        for group in reversed(groups[start]):
            if group.release > now:
                continue
            candidate = state.append(group, link, now)
            if candidate is None or (deadline is not None and candidate.returned > deadline):
                continue
            updated = extend(summary, group.total)
            if not accepts(updated, outer_bits):
                continue
            if enclosures is not None and not all(
                admissible_totals(lane, outer_bits, low, high, exponent)
                for lane, (low, high, exponent) in zip(updated, enclosures[group.stop], strict=True)
            ):
                rejected += 1
                continue
            state, start, summary = candidate, group.stop, updated
            break
        else:
            return None, len(state.stops), rejected
    return state, len(state.stops), rejected
