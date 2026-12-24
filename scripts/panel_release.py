"""Certify a contraction with one weight context and a bounded lookahead FIFO.

An issue frame can normalize one record and consume one normalized record.
A weight change occupies the matrix port for p frames. The first panel is
resident. One record has the same width before and after normalization.
"""
from dataclasses import dataclass
from typing import NamedTuple


@dataclass(frozen=True)
class Machine:
    rows: int
    panels: int
    sum_slots: int
    result_slots: int
    fifo: int
    program: int

    def __post_init__(self):
        if self.rows < 1 or self.panels < 2 or self.sum_slots < 1:
            raise ValueError("invalid shape or accumulator width")
        if min(self.fifo, self.program, self.slack) < 0:
            raise ValueError("the initial raw image must fit")

    @property
    def slack(self):
        return self.result_slots - self.rows * self.panels


class Run(NamedTuple):
    panel: int
    count: int


@dataclass(frozen=True)
class Plan:
    idle: int
    runs: tuple[Run, ...]

    def cost(self, machine):
        changes = len(self.runs) - 1
        return machine.rows * machine.panels + changes * machine.program + self.idle


def advance(machine, progress, panel, credit):
    """Saturate a panel. Counts are cumulative, in ascending row order."""
    if panel:
        end = progress[panel - 1]
    elif machine.sum_slots == 1:
        end = machine.rows
    else:
        width = machine.sum_slots
        released = sum(progress[1:-1]) + (width + 1) * progress[-1]
        allowance = (machine.slack + credit + released) // (width - 1)
        sums_only = progress[-1] + machine.result_slots // width
        end = min(machine.rows, allowance, sums_only)
    return progress[:panel] + (end,) + progress[panel + 1:]


def dominates(left, right):
    return all(a >= b for a, b in zip(left, right, strict=True))


def keep_maximal(frontier, state, runs):
    if any(dominates(old, state) for old in frontier):
        return
    for old in list(frontier):
        if dominates(state, old):
            del frontier[old]
    frontier[state] = runs


def reach(machine, limit, idle):
    """Try up to limit charged slots, allowing a paid wait in any slot."""
    states = {(0,) * machine.panels: ()}
    for index in range(limit):
        credit = min(machine.fifo, idle + index * machine.program)
        successors = {}
        for state, runs in states.items():
            for panel in range(machine.panels if index else 1):
                updated = advance(machine, state, panel, credit)
                run = Run(panel, updated[panel] - state[panel])
                candidate = runs + (run,)
                if updated[-1] == machine.rows:
                    return Plan(idle, candidate)
                keep_maximal(successors, updated, candidate)
        states = successors
    return None


def solve(machine):
    """Return a minimum-time witness, or None if no first issue can fit."""
    needed = max(0, machine.sum_slots - 1 - machine.slack)
    if machine.result_slots < machine.sum_slots or needed > machine.fifo:
        return None
    if not machine.program or machine.sum_slots == 1:
        # With free changes, completing one row releases all its storage.
        repeats = machine.rows if machine.sum_slots > 1 else 1
        runs = tuple(Run(panel, machine.rows // repeats)
                     for panel in range(machine.panels))
        return Plan(needed, runs * repeats)

    best = None
    for limit in range(machine.panels, machine.panels * machine.rows + 1):
        base = machine.panels * machine.rows + (limit - 1) * machine.program
        if best and base + needed >= best.cost(machine):
            break
        high = machine.fifo
        if best:
            high = min(high, best.cost(machine) - base - 1)
        plan = reach(machine, limit, high)
        if plan is None:
            continue
        low = needed
        while low < high:
            mid = (low + high) // 2
            trial = reach(machine, limit, mid)
            if trial is None:
                low = mid + 1
            else:
                high = mid
                plan = trial
        if best is None or plan.cost(machine) < best.cost(machine):
            best = plan
    return best
