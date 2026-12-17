"""Finite bank schedules with legal rereads and retained activation copies."""

from bisect import bisect_left
from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class Word:
    bank: int
    ready: int
    expiry: int
    uses: tuple[int, ...]


def match_available(calendar, jobs, cut):
    """Maximum-cardinality matching of unit read intervals to available slots."""
    free = list(calendar[bisect_left(calendar, cut):])
    reads = {}
    for deadline, ready, key in sorted(jobs):
        index = bisect_left(free, ready)
        if index < len(free) and free[index] < deadline:
            reads[key] = free.pop(index)
    return reads


def reload_bound(words, slots, cut):
    """Minimum carry at this cut when considering the next use of every word."""
    future = [[] for _ in slots]
    carry = 0
    for key, word in enumerate(words):
        first = bisect_left(word.uses, cut + 1)
        if first == len(word.uses):
            continue
        ready = max(cut, word.ready)
        deadline = min(word.expiry, word.uses[first])
        carry += 1
        if ready < deadline:
            future[word.bank].append((deadline, ready, key))
    # Unit outputs with interval eligibility. In increasing deadline
    # order, giving a job its earliest available slot maximizes cardinality.
    return carry - sum(len(match_available(calendar, jobs, cut))
                       for calendar, jobs in zip(slots, future, strict=True) if jobs)


def read_groups(word, splits):
    """Create one read interval and last use per consecutive group of uses."""
    first = 0
    ready = word.ready
    for index in (*splits, len(word.uses) - 1):
        yield ready, min(word.expiry, word.uses[first]), word.uses[index]
        first = index + 1
        ready = max(word.ready, word.uses[index])


def latest_schedule(words, slots, splits):
    """Maximize lateness of cumulative deliveries for a fixed partition."""
    jobs = [[] for _ in slots]
    for key, word in enumerate(words):
        for ready, deadline, last in read_groups(word, splits[key]):
            jobs[word.bank].append((ready, deadline, last, key))
    trace = []
    for bank, work in enumerate(jobs):
        if not work:
            continue
        free = list(slots[bank])
        for ready, deadline, last, key in sorted(work, reverse=True):
            index = bisect_left(free, deadline) - 1
            if index < 0 or free[index] < ready:
                return None
            trace.append((key, free.pop(index), last))
    return trace


def occupancy(trace, end):
    """Words retained after uses at each time boundary. Last uses may bypass."""
    events = [0] * (end + 1)
    for _, slot, last in trace:
        assert 0 <= slot < last <= end
        events[slot + 1] += 1
        events[last] -= 1
    live = []
    total = 0
    for delta in events:
        total += delta
        live.append(total)
    assert total == 0 and min(live) >= 0
    return live


def possible_splits(word, calendar):
    result = []
    for index, (first, later) in enumerate(zip(word.uses, word.uses[1:])):
        start = bisect_left(calendar, max(first, word.ready))
        if start < len(calendar) and calendar[start] < min(later, word.expiry):
            result.append(index)
    return tuple(result)


def partition_frontier(words, slots):
    """Exact small frontier of peak retained capacity versus read count."""
    choices = []
    for word in words:
        cuts = possible_splits(word, slots[word.bank])
        choices.append(tuple(tuple(cut for cut, chosen in zip(cuts, mask, strict=True) if chosen)
                             for mask in product((False, True), repeat=len(cuts))))
    end = max(word.uses[-1] for word in words)
    best = [None] * (len(words) + 1)
    for splits in product(*choices):
        trace = latest_schedule(words, slots, splits)
        if trace is None:
            continue
        peak = max(occupancy(trace, end))
        for memory in range(peak, len(best)):
            if best[memory] is None or len(trace) < best[memory]:
                best[memory] = len(trace)
    return best


def subsets(values):
    for mask in range(1 << len(values)):
        yield tuple(value for index, value in enumerate(values) if mask & (1 << index))


def enumerate_register_states(words, slots, capacity):
    """Independent exhaustive oracle, making read and discard decisions by tick."""
    end = max(word.uses[-1] for word in words)
    states = {frozenset(): 0}
    assert all(word.uses[0] > 0 for word in words)
    for tick in range(end):
        used = {key for key, word in enumerate(words) if tick + 1 in word.uses}
        future = {key for key, word in enumerate(words) if tick + 1 < word.uses[-1]}
        available = [{key for key, word in enumerate(words)
                      if word.bank == bank and word.ready <= tick < word.expiry
                      and tick < word.uses[-1]} if tick in calendar else set()
                     for bank, calendar in enumerate(slots)]
        after = {}
        for history, count in states.items():
            for reads in product(*[(None, *sorted(valid - history)) for valid in available]):
                incoming = frozenset(key for key in reads if key is not None)
                delivered = history | incoming
                if not used.issubset(delivered):
                    continue
                total = count + len(incoming)
                for carry in subsets(sorted(delivered & future)):
                    if len(carry) <= capacity:
                        state = frozenset(carry)
                        after[state] = min(after.get(state, total), total)
        states = after
    return states.get(frozenset())
