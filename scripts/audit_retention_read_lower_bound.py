"""Compare interval-cover bounds with independent exhaustive bank schedules."""

from itertools import combinations_with_replacement, product
from random import Random

from retention_read_lower_bound import gap_intervals, minimum_interval_cover, read_floor
from window_read_retention import (
    Word, enumerate_register_states, latest_schedule, occupancy,
    partition_frontier, reload_bound, subsets,
)


def cover_controls():
    intervals = [(start, end) for start in range(4) for end in range(start, 4)]
    checked = 0
    for available in combinations_with_replacement(intervals, 3):
        covers = [(len(selection), [sum(start <= cut <= end for start, end in selection) for cut in range(4)])
                  for selection in subsets(available)]
        for demand in product(range(3), repeat=4):
            expected = min((count for count, cover in covers
                            if all(have >= need for have, need in zip(cover, demand, strict=True))), default=None)
            assert minimum_interval_cover(demand, available) == expected
            checked += 1
    return checked


def random_case(rng):
    banks, end = 2, 8
    words = []
    for _ in range(4):
        bank = rng.randrange(banks)
        first = rng.randrange(1, end + 1)
        uses = [first, *rng.sample(range(first + 1, end + 1), rng.randrange(min(3, end - first + 1)))]
        ready = rng.randrange(min(4, first))
        expiry = rng.randrange(max(ready + 1, first - 2), end + 1)
        words.append(Word(bank, ready, expiry, tuple(sorted(uses))))
    calendar = tuple(tuple(tick for tick in range(end) if rng.random() < 0.8) for _ in range(banks))
    return words, calendar


def study():
    rng = Random(20261217)
    cases = 2200
    feasible = checked = strict = exact = loose_capacity = 0
    witnesses = {}
    for _ in range(cases):
        words, slots = random_case(rng)
        truth = partition_frontier(words, slots)
        assert truth == [enumerate_register_states(words, slots, capacity) for capacity in range(5)]
        if truth[-1] is None:
            continue
        feasible += 1
        end = max(word.uses[-1] for word in words)
        trace = latest_schedule(words, slots, ((),) * len(words))
        live = occupancy(trace, end)
        intervals = gap_intervals(words, slots)
        bottom = max(reload_bound(words, slots, cut) for cut in range(end + 1))
        actual_capacity = next(i for i, count in enumerate(truth) if count is not None)
        assert bottom <= actual_capacity
        loose_capacity += bottom < actual_capacity
        for capacity, reads in enumerate(truth):
            bound = read_floor(live, capacity, intervals)
            peak_deficit = max(0, max(live) - capacity)
            if bound is None:
                assert reads is None
            else:
                assert bound >= peak_deficit
                if reads is not None:
                    assert len(words) + bound <= reads
                    exact += len(words) + bound == reads
            if capacity < max(live) and (bound is None or bound > peak_deficit):
                strict += 1
                if reads is not None and "stronger_feasible" not in witnesses:
                    witnesses["stronger_feasible"] = dict(words=[vars(word) for word in words], slots=slots,
                                                         live=live, intervals=intervals, capacity=capacity,
                                                         peak_deficit=peak_deficit, lower=bound, reads=reads)
            checked += 1
    return dict(cases=cases, feasible=feasible, checked=checked, strict=strict, exact=exact,
                loose_capacity=loose_capacity, covers=cover_controls(), witnesses=witnesses)
