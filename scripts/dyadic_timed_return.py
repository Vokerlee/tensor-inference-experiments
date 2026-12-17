"""Use available phase bits under charged checks, storage, and return service."""

from dataclasses import dataclass

from dyadic_phase_service import service, start_after_reservations
from dyadic_reduction_partition import Schedule, accepts, extend, summarize
from dyadic_suffix_congruence import has_admissible_total


@dataclass(frozen=True)
class DecisionResult:
    complete: bool
    state: Schedule
    last_decision: int
    rejected: int
    guard_lanes: int
    guard_ticks: int
    missed_after_check: int
    late_rejections: int
    late_ticks: int
    launches: tuple


def finish_group(state, group, link, now, reservations):
    start = max(state.commit, group.release, now)
    if start >= group.expiration:
        return None
    commit = max(start + group.duration, state.returned)
    sent = start_after_reservations(commit, link, reservations)
    return Schedule(commit, sent + link, (*state.stops, group.stop))


def use_rule(updated, entries, precise, when, tick, outer_bits):
    checks = 0
    late = None
    feasible = True
    for lane, interval, detailed, ready in zip(updated, entries, precise, when, strict=True):
        low, high, exponent, residue = detailed if ready is not None and ready <= tick else interval
        if low <= 0 <= high and residue == 0:
            continue
        checks += 1
        if not has_admissible_total(lane, outer_bits, low, high, exponent, residue):
            feasible = False
            break
    if feasible:
        for lane, detailed, ready in zip(updated, precise, when, strict=True):
            if ready is None or ready <= tick:
                continue
            low, high, exponent, residue = detailed
            if (not low <= 0 <= high or residue) and not has_admissible_total(lane, outer_bits, low, high, exponent, residue):
                late = ready-tick if late is None else min(late, ready-tick)
    return feasible, checks, late


def timed_return(groups, releases, expirations, lanes, outer_bits, link, hold, deadline,
                 enclosures, phase, ready, reservations, guard_lanes_per_tick,
                 cancellation_only=False):
    state = Schedule(0, 0, ())
    summary = summarize(((0,) * lanes,))
    start = rejected = checked = ticks = missed = too_late = late_ticks = 0
    launches = []
    now = 0
    while start < len(groups):
        earliest = max(state.commit, releases[start])
        now = min(earliest + hold, expirations[start] - 1)
        if now < earliest:
            now = earliest
            break
        for group in reversed(groups[start]):
            if group.release > now:
                continue
            candidate = finish_group(state, group, link, now, reservations)
            if candidate is None or (deadline is not None and candidate.returned > deadline):
                continue
            updated = extend(summary, group.total)
            if not accepts(updated, outer_bits):
                continue
            if cancellation_only:
                budget = service(lanes, guard_lanes_per_tick)
                with_check = finish_group(state, group, link, now + budget, reservations)
                visible = any(t is not None and t <= now for t in ready[group.stop])
                if with_check != candidate or not visible:
                    launches.append((now, group.stop))
                    state, start, summary = candidate, group.stop, updated
                    break
            good, new_checks, unavailable = use_rule(
                updated, enclosures[group.stop], phase[group.stop], ready[group.stop], now, outer_bits,
            )
            checked += new_checks
            charge = service(new_checks, guard_lanes_per_tick)
            ticks += charge
            now += charge
            if not good:
                rejected += 1
                if cancellation_only:
                    return DecisionResult(False, state, now, rejected, checked, ticks, missed,
                                          too_late, late_ticks, tuple(launches))
                continue
            if unavailable is not None:
                too_late += 1
                late_ticks += unavailable
            candidate = finish_group(state, group, link, now, reservations)
            if candidate is None or (deadline is not None and candidate.returned > deadline):
                missed += 1
                continue
            launches.append((now, group.stop))
            state, start, summary = candidate, group.stop, updated
            break
        else:
            break
    return DecisionResult(start == len(groups), state, now, rejected, checked, ticks, missed, too_late, late_ticks, tuple(launches))
