"""Request one phase bit for a selected receiver lane within return slack."""

from dataclasses import dataclass

from dyadic_phase_service import service
from dyadic_reduction_partition import Schedule, extend, summarize
from dyadic_suffix_congruence import has_admissible_total
from dyadic_timed_return import finish_group


@dataclass(frozen=True)
class DemandBudget:
    lead: int
    residence: int
    lanes_per_tick: int
    words_per_tick: int
    read_bytes_per_tick: int | None
    fused: bool


@dataclass(frozen=True)
class PhaseQuery:
    lane: int
    contributors: tuple
    words: int
    read_bytes: int
    start: int
    finish: int
    allowed: int


def phase_choices(prefix, interval, precision):
    """Classify both phase hypotheses without reading the actual bit."""
    low, high, unit, _ = interval
    return tuple(
        has_admissible_total(prefix, precision, low, high, unit + 1, bit << unit)
        for bit in (0, 1)
    )


def available_slack(state, group, link, now, baseline_group):
    """Largest launch delay preserving source liveness and the commit/return."""
    latest_by_commit = baseline_group.commit - group.duration
    latest_by_expiration = group.expiration - 1
    return max(0, min(latest_by_commit, latest_by_expiration) - now)


def demand_choices(prefix, ordinary, useful, support, widths, releases, stop, now, slack, precision, budget):
    """Choose from metadata and timings only; the true parity is deliberately absent."""
    lanes = tuple(i for i, bit in enumerate(useful) if bit)
    if not lanes or not slack:
        return None, 0, 0, 0
    scan = service(len(lanes), budget.lanes_per_tick)
    earliest = now if budget.fused else now + scan
    if budget.fused and scan > 1:
        return None, 0, 0, 0
    if not budget.fused and scan + 2 > slack:
        return None, 0, 0, 0
    candidates = []
    fitting = 0
    for lane in lanes:
        contributors = support[stop][lane]
        if not contributors:
            continue
        words = sum((widths[index] + 63) // 64 for index in contributors)
        data_ready = max(releases[i] - budget.lead for i in contributors)
        expires = min(releases[i] - budget.lead + budget.residence for i in contributors)
        start = max(earliest, data_ready)
        read_bytes = 8 * words if budget.read_bytes_per_tick is not None else 0
        fetch = service(read_bytes, budget.read_bytes_per_tick)
        probes = service(words, budget.words_per_tick)
        if budget.fused:
            if max(fetch, probes) > 1:
                continue
            finish = start + 1
            release = finish
        else:
            finish = start + fetch + probes + 1
            release = start + max(1, fetch)
        if release > expires or finish > now + slack:
            continue
        fitting += 1
        even, odd = phase_choices(prefix[lane], ordinary[lane], precision)
        if even == odd:
            continue
        allowed = int(odd)
        candidates.append(PhaseQuery(lane, contributors, words, read_bytes, start, finish, allowed))
    # Prefer the least word work, then the earliest finish and a fixed lane order.
    choice = min(candidates, key=lambda query: (query.words, query.finish, query.lane), default=None)
    return choice, fitting, len(candidates), scan if fitting else 0


def demand_return(baseline, groups, releases, lanes, precision, link, ordinary, phase,
                  needed, support, widths, budget):
    """Follow a fixed baseline trace and cancel only on one sound late certificate."""
    state = Schedule(0, 0, ())
    summary = summarize(((0,) * lanes,))
    considered = eligible = issued = checked = ticks = words = read_bytes = 0
    observation = None
    start = 0
    for now, stop in baseline.launches:
        group, = (g for g in groups[start] if g.stop == stop)
        unmodified = finish_group(state, group, link, now, ())
        assert unmodified is not None
        summary = extend(summary, group.total)
        slack = available_slack(state, group, link, now, unmodified)
        query, fit, candidates, scan = demand_choices(
            summary, ordinary[stop], needed[stop], support, widths, releases,
            stop, now, slack, precision, budget,
        )
        considered += fit
        eligible += candidates
        ticks += scan
        checked += int(scan > 0) * sum(needed[stop])
        if query is not None:
            issued += 1
            words += query.words
            read_bytes += query.read_bytes
            ticks += 0 if budget.fused else query.finish - (now + scan)
            assert finish_group(state, group, link, query.finish, ()) == unmodified
            low, high, exponent, residue = phase[stop][query.lane]
            bit = residue >> (exponent - 1)
            assert bit in (0, 1)
            if bit != query.allowed:
                assert not has_admissible_total(summary[query.lane], precision, low, high, exponent, residue)
                # The earlier prefix and its actual suffix cannot be completed
                # by any grouping, even though no future sum was used in selection.
                assert not baseline.complete
                observation = (stop, query.lane, query.contributors, query.finish)
                break
        state = unmodified
        start = stop
    if observation is None:
        assert state == baseline.state
    return dict(complete=baseline.complete, returns=len(state.stops), returned=state.returned,
                checked_lanes=checked, guard_ticks=ticks, fitting_lanes=considered,
                informative_lanes=eligible, queries=issued, words=words, bitmap_bytes=read_bytes,
                observation=observation)


def dependencies(bounds, tails):
    """Expose the min-grid atom list for each possible cut and receiver lane."""
    return tuple(tuple(
        tuple(i for i in range(stop, len(bounds)) if bounds[i][lane][2] == exponent-1)
        if exponent else ()
        for lane, (_, _, exponent, _) in enumerate(row)
    ) for stop, row in enumerate(tails))
