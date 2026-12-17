"""Synthesize local reductions under a finite return and exactness contract."""

from dataclasses import dataclass

from dyadic_reduction_exactness import ExtremalSubsets
from dyadic_suffix_congruence import has_admissible_total


def summarize(vectors):
    return tuple(ExtremalSubsets.observe(lane) for lane in zip(*vectors, strict=True))


def accepts(summary, precision):
    return all(lane is None or lane.required_precision()[0] <= precision for lane in summary)


def extend(summary, atoms):
    return tuple(None if left is None else left.merge(right) for left, right in zip(summary, atoms, strict=True))


def key(summary):
    return tuple(
        None if s is None else (s.positive, s.negative, tuple(sorted(s.minima.items())))
        for s in summary
    )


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


def timing_frontier(groups, link, deadline):
    states = [[] for _ in range(len(groups) + 1)]
    states[0].append((None, Schedule(0, 0, ())))
    for start, available in enumerate(groups):
        for _, schedule in states[start]:
            for group in available:
                candidate = schedule.append(group, link)
                if candidate is not None and (deadline is None or candidate.returned <= deadline):
                    offer(states[group.stop], (None, candidate))
    return states[-1]


def grouped_subtotals(vectors, stops):
    return tuple(tuple(sum(lane) for lane in zip(*vectors[a:b], strict=True))
                 for a, b in zip((0, *stops[:-1]), stops, strict=True))


def ordered_frontier(records):
    return tuple(sorted((state for _, state in records), key=lambda s: (s.returned, len(s.stops))))


def tail_summaries(vectors):
    current = summarize((tuple(0 for _ in vectors[0]),))
    tails = [current]
    for vector in reversed(vectors):
        current = extend(current, summarize((vector,)))
        tails.append(current)
    return tuple(reversed(tails))


def remaining_returns(groups):
    counts = [None] * len(groups) + [0]
    for i, options in reversed(list(enumerate(groups))):
        counts[i] = min((1 + counts[g.stop] for g in options if counts[g.stop] is not None), default=None)
    return counts


def synthesize(vectors, groups, outer_bits, link, deadline=None, prune_suffix=True, max_entries=None):
    """Return witnessed optima or a bounded frontier with an explicit incomplete flag."""
    suffix = suffix_totals(vectors)
    if not accepts(suffix[0], outer_bits):
        return (), {"whole_sum": 1}
    tails = tail_summaries(vectors)
    root = tuple(
        None if complete.required_precision()[0] <= outer_bits else empty
        for complete, empty in zip(tails[0], tails[-1], strict=True)
    )
    relaxed = timing_frontier(groups, link, deadline)
    frontier = [(None, state) for _, state in relaxed
                if accepts(summarize(grouped_subtotals(vectors, state.stops)), outer_bits)]
    checks = {"whole_sum": 0, "entries": 0, "source_window": 0, "deadline": 0,
              "outer_prefix": 0, "suffix_collapse": 0, "dominated": 0,
              "trivial_outer": int(all(lane is None for lane in root)),
              "closed_relaxation": int(len(frontier) == len(relaxed)), "bound": 0, "incomplete": 0}
    if checks["closed_relaxation"]:
        return ordered_frontier(frontier), checks

    minimum = remaining_returns(groups)
    states = [{key(root): [(root, Schedule(0, 0, ()))]}]
    states.extend({} for _ in vectors)
    for index, edges in enumerate(groups):
        for records in states[index].values():
            for summary, schedule in records:
                for group in edges:
                    checks["entries"] += 1
                    if max_entries is not None and checks["entries"] > max_entries:
                        checks["incomplete"] = 1
                        return ordered_frontier(frontier), checks
                    next_schedule = schedule.append(group, link)
                    if next_schedule is None:
                        checks["source_window"] += 1
                        continue
                    if deadline is not None and next_schedule.returned > deadline:
                        checks["deadline"] += 1
                        continue
                    residual = minimum[group.stop]
                    if residual is None or any(
                        prior.returned <= next_schedule.returned + link * residual
                        and len(prior.stops) <= len(next_schedule.stops) + residual
                        for _, prior in frontier
                    ):
                        checks["bound"] += 1
                        continue
                    next_summary = extend(summary, group.total)
                    if not accepts(next_summary, outer_bits):
                        checks["outer_prefix"] += 1
                        continue
                    if prune_suffix and not accepts(extend(next_summary, suffix[group.stop]), outer_bits):
                        checks["suffix_collapse"] += 1
                        continue
                    if group.stop == len(vectors):
                        offer(frontier, (next_summary, next_schedule))
                        continue
                    exhaustive_tail = extend(next_summary, tails[group.stop])
                    next_summary = tuple(
                        None if upper is None or upper.required_precision()[0] <= outer_bits else lane
                        for lane, upper in zip(next_summary, exhaustive_tail, strict=True)
                    )
                    selected = states[group.stop].setdefault(key(next_summary), [])
                    if not offer(selected, (next_summary, next_schedule)):
                        checks["dominated"] += 1
        states[index].clear()
    return ordered_frontier(frontier), checks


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
                (low <= 0 <= high and residue == 0)
                or has_admissible_total(lane, outer_bits, low, high, exponent, residue)
                for lane, (low, high, exponent, residue) in zip(updated, enclosures[group.stop], strict=True)
            ):
                rejected += 1
                continue
            state, start, summary = candidate, group.stop, updated
            break
        else:
            return None, len(state.stops), rejected
    return state, len(state.stops), rejected
