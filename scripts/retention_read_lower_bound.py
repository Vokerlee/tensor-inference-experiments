"""Extra bank-read lower bounds across several time cuts."""

from bisect import bisect_left
from heapq import heappop, heappush


def gap_intervals(words, slots):
    """Integer cuts at which an evicted value could still be reloaded."""
    intervals = []
    for word in words:
        calendar = slots[word.bank]
        for prior, next_use in zip(word.uses, word.uses[1:]):
            index = bisect_left(calendar, min(word.expiry, next_use)) - 1
            if index >= 0 and calendar[index] >= max(prior, word.ready):
                intervals.append((prior, calendar[index]))
    return sorted(intervals)


def minimum_interval_cover(required, intervals):
    """Unit-cost interval multicover for nonnegative demands at integer cuts."""
    index = count = 0
    eligible = []
    selected = []
    for cut, demand in enumerate(required):
        if not demand:
            continue
        while index < len(intervals) and intervals[index][0] <= cut:
            heappush(eligible, -intervals[index][1])
            index += 1
        while selected and selected[0] < cut:
            heappop(selected)
        while len(selected) < demand:
            if not eligible or -eligible[0] < cut:
                return None
            heappush(selected, -heappop(eligible))
            count += 1
    return count


def read_floor(one_read_live, capacity, intervals):
    \"\"\"Minimum additional reads forced by all one-read occupancy deficits.\"\"\"
    return minimum_interval_cover((max(0, live - capacity) for live in one_read_live), intervals)
