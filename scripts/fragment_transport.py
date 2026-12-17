"""Schedule a fixed fragment trace with RHS prefetch and result credits."""

from collections import OrderedDict, deque
from dataclasses import dataclass
from functools import lru_cache
from itertools import product


@dataclass(frozen=True)
class Subgroup:
    """Ordered (RHS key, LHS ready tick) pairs and following vector work."""

    issues: tuple
    vector_ticks: int


@dataclass(frozen=True)
class Cohort:
    subgroups: tuple
    return_ticks: int


@dataclass(frozen=True)
class Step:
    lhs_ready: int
    # Previous user of the reused slot, or -1 for no predecessor.
    victim: int
    miss: bool


def assign(cohorts, slots):
    """Freeze eviction order and record the slot reuse dependency on each miss."""
    assert slots > 0
    cache = OrderedDict()
    steps = []
    cuts = []
    for cohort in cohorts:
        subgroups = []
        for batch in cohort.subgroups:
            for key, ready in batch.issues:
                miss = key not in cache
                victim = -1
                if miss and len(cache) == slots:
                    _, victim = cache.popitem(last=False)
                cache[key] = len(steps)
                cache.move_to_end(key)
                steps.append(Step(ready, victim, miss))
            subgroups.append((len(steps), batch.vector_ticks))
        cuts.append((tuple(subgroups), cohort.return_ticks))
    return tuple(steps), tuple(cuts)


@lru_cache(maxsize=32)
def calendar_slots(calendar, direction):
    return tuple(index for index, slot in enumerate(calendar) if slot == direction)


def transfer(start, count, direction, calendar):
    """Finish an ordered transfer on disjoint periodic slots or a private port."""
    if not count or not calendar:
        return start + count
    shares = calendar_slots(calendar, direction)
    assert shares and set(calendar) == {"W", "R"}
    period, phase = divmod(start, len(calendar))
    first = sum(position < phase for position in shares)
    periods, index = divmod(first + count - 1, len(shares))
    return (period + periods) * len(calendar) + shares[index] + 1


def schedule(compiled, matrix_ticks, load_ticks, depth, credits, calendar="", serial=False):
    """Earliest legal time for this issue order, victim assignment and slots.

    Depth counts additional issue instructions eligible for prefetch. A
    prefetch cannot write its assigned slot until the previous user retires.
    One credit reserves one transient subgroup until its vector work ends.
    """
    assert matrix_ticks > 0 and load_ticks > 0 and depth >= 0 and credits > 0
    assert not serial or (not depth and credits == 1 and not calendar)
    steps, cohorts = compiled
    rhs_clock = matrix = vector = returned = 0
    matrix_wait_rhs = matrix_wait_lhs = rhs_loads = vector_ticks = write_ticks = 0
    issue = 0
    completions = []
    for subgroups, write_cost in cohorts:
        pending = deque()
        for boundary, vector_cost in subgroups:
            credit = pending.popleft() if len(pending) == credits else 0
            matrix = max(matrix, returned, credit)
            for index in range(issue, boundary):
                step = steps[index]
                if step.miss:
                    lookback = index - depth - 1
                    release = completions[lookback] if lookback >= 0 else 0
                    victim_ready = completions[step.victim] if step.victim >= 0 else 0
                    rhs_clock = transfer(max(rhs_clock, release, victim_ready,
                                             max(matrix, step.lhs_ready) if serial else 0),
                                         load_ticks, "W", calendar)
                    rhs_loads += 1
                available = max(matrix, step.lhs_ready)
                matrix_wait_lhs += available - matrix
                start = max(available, rhs_clock) if step.miss else available
                matrix_wait_rhs += start - available
                matrix = start + matrix_ticks
                completions.append(matrix)
            issue = boundary
            vector = max(vector, matrix) + vector_cost
            vector_ticks += vector_cost
            pending.append(vector)
        returned = transfer(vector, write_cost, "R", calendar)
        write_ticks += write_cost
    assert issue == len(steps)
    load_work = rhs_loads * load_ticks
    demand = max(issue * matrix_ticks, load_work, vector_ticks, write_ticks)
    if calendar:
        demand = max(demand, load_work + write_ticks)
    assert returned >= demand
    return dict(last=returned, first_issue_count=issue, rhs_loads=rhs_loads,
                rhs_work=load_work, vector_work=vector_ticks, return_work=write_ticks,
                matrix_wait_lhs=matrix_wait_lhs, matrix_wait_rhs=matrix_wait_rhs, work_bound=demand)


def controls():
    checked = 0
    for calendar, direction, start, count in product(("WR", "WWR", "RWWWR"), "WR", range(12), range(13)):
        slow = start
        todo = count
        while todo:
            todo -= calendar[slow % len(calendar)] == direction
            slow += 1
        assert transfer(start, count, direction, calendar) == slow
        checked += 1

    # Loading through a spare slot can overlap a prior issue; Eviction
    # from that issue's own slot enforces a true read-before-overwrite edge.
    trace = (Cohort((Subgroup((("a", 0), ("b", 0)), 0),), 0),)
    for slots, depth in product((1, 2), (0, 1)):
        compiled = assign(trace, slots)
        measured = schedule(compiled, 4, 3, depth, 1)
        assert measured["last"] == (11 if slots == 2 and depth == 1 else 14)
    # A distant old use allows prefetch into a formerly occupied slot even
    # when the immediately preceding issue remains in flight.
    trace = (Cohort((Subgroup((("a", 0), ("b", 0), ("c", 0)), 0),), 0),)
    assert schedule(assign(trace, 2), 4, 3, 2, 1)["last"] == 15
    trace = (Cohort((Subgroup((("a", 0),), 5), Subgroup((("a", 0),), 5)), 1),)
    assert schedule(assign(trace, 1), 4, 3, 0, 1)["last"] == 22
    assert schedule(assign(trace, 1), 4, 3, 0, 2)["last"] == 18

    # Fixed victims, FIFO order and calendar make relaxed credit and
    # prefetch constraints monotone. Exercise both hit/miss patterns.
    for pattern in product(range(3), repeat=5):
        trace = (Cohort(tuple(Subgroup(((key, (index % 2) * 7),), index % 3)
                               for index, key in enumerate(pattern)), 2),)
        for slots, calendar in product((1, 2), ("", "WWR")):
            compiled = assign(trace, slots)
            previous = None
            for depth in (0, 1, 3):
                narrow = schedule(compiled, 2, 3, depth, 1, calendar)
                wide = schedule(compiled, 2, 3, depth, 2, calendar)
                assert wide["last"] <= narrow["last"]
                if previous is not None:
                    assert narrow["last"] <= previous
                previous = narrow["last"]
                checked += 1
    return checked + 7
