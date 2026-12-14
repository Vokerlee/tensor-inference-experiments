"""Exact cost profiles over an unknown initial fixed-grid filter state.

Observations must be disclosed and independent of that unknown state.
Prices count declared target work; update counters count host analysis work.
This module assumes neither a neural feedback contract nor free acquisition.
"""

from dataclasses import dataclass


def integer(value, *, minimum=None):
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError("An integer satisfying the declared bound is required")
    return value


@dataclass(frozen=True)
class Step:
    observation: int
    lower: int
    upper: int
    baseline: int = 0
    mode_price: int = 1
    switch_price: int = 0

    def __post_init__(self):
        integer(self.observation, minimum=0)
        integer(self.lower)
        integer(self.upper)
        if self.lower >= self.upper:
            raise ValueError("Hysteresis thresholds must be strictly ordered")
        for value in (self.baseline, self.mode_price, self.switch_price):
            integer(value, minimum=0)


def advance(state, mode, step):
    total = state + step.observation
    quotient, odd = divmod(total, 2)
    following = quotient + int(odd and quotient % 2)
    if following <= step.lower:
        selected = 0
    elif following >= step.upper:
        selected = 1
    else:
        selected = mode
    charge = step.baseline + step.mode_price * selected + step.switch_price * (selected != mode)
    return following, selected, charge


@dataclass(frozen=True)
class Cell:
    lower: int
    upper: int
    prefix_cost: int
    group: int = -1


@dataclass
class Tail:
    state: int
    mode: int
    cost: int = 0


class CostProfile:
    """One causal profile; no future observations and no reference-value query."""

    def __init__(self, maximum, lower, upper, initial_mode):
        self.maximum = integer(maximum, minimum=1)
        self.lower, self.upper = integer(lower, minimum=0), integer(upper, minimum=0)
        if not self.lower <= self.upper <= self.maximum:
            raise ValueError("A nonempty initial interval inside the grid is required")
        if type(initial_mode) is not int or initial_mode not in (0, 1):
            raise ValueError("A known initial mode bit is required")
        self.initial_mode = initial_mode
        width = upper - lower
        self.startup = 0 if width <= 2 else (width - 2).bit_length()
        self.steps = 0
        self.prefix = []
        self.cells = [Cell(lower, upper, 0)]
        self.tails = None
        self.previous_cut = lower if initial_mode else upper + 1
        self.replay_updates = 0
        self.tail_updates = 0
        if self.startup == 0:
            self._prepare()

    @property
    def ready(self):
        return self.tails is not None

    def _replay(self, initial):
        state, mode, score = initial, self.initial_mode, 0
        for step in self.prefix:
            state, mode, charge = advance(state, mode, step)
            score += charge
            self.replay_updates += 1
        return state, mode, score

    def _first(self, predicate):
        lower, upper = self.lower, self.upper + 1
        while lower < upper:
            middle = (lower + upper) // 2
            if predicate(middle):
                upper = middle
            else:
                lower = middle + 1
        return lower

    def _split(self, cut):
        cells = []
        for cell in self.cells:
            if cell.lower < cut <= cell.upper:
                cells.extend((Cell(cell.lower, cut - 1, cell.prefix_cost),
                              Cell(cut, cell.upper, cell.prefix_cost)))
            else:
                cells.append(cell)
        self.cells = cells

    def _prepare(self):
        lowest = self._replay(self.lower)[0]
        highest = self._replay(self.upper)[0]
        if highest - lowest > 2:
            raise ValueError("The fixed-grid image-rank premise failed")
        for level in range(lowest + 1, highest + 1):
            self._split(self._first(lambda initial: self._replay(initial)[0] >= level))
        groups, tails, cells = {}, [], []
        for cell in self.cells:
            state, mode, score = self._replay(cell.lower)
            if score != cell.prefix_cost:
                raise ValueError("Prefix cost was lost during state reduction")
            key = state, mode
            if key not in groups:
                groups[key] = len(tails)
                tails.append(Tail(state, mode))
            cells.append(Cell(cell.lower, cell.upper, cell.prefix_cost, groups[key]))
        if len(tails) > 4 or len(cells) > self.startup + 3:
            raise ValueError("The fixed-grid profile bound failed")
        self.cells, self.tails = cells, tails
        self.prefix.clear()

    def append(self, step):
        if not isinstance(step, Step) or step.observation > self.maximum:
            raise ValueError("A disclosed observation inside the fixed grid is required")
        self.steps += 1
        if self.ready:
            for tail in self.tails:
                tail.state, tail.mode, charge = advance(tail.state, tail.mode, step)
                tail.cost += charge
                self.tail_updates += 1
            return
        self.prefix.append(step)
        cut = self._first(lambda initial: self._replay(initial)[1] == 1)
        self._split(cut)
        cells = []
        for cell in self.cells:
            selected = int(cell.lower >= cut)
            previous = int(cell.lower >= self.previous_cut)
            charge = step.baseline + step.mode_price * selected + step.switch_price * (selected != previous)
            cells.append(Cell(cell.lower, cell.upper, cell.prefix_cost + charge))
        self.cells, self.previous_cut = cells, cut
        if self.steps == self.startup:
            self._prepare()

    def profile(self):
        return [(cell.lower, cell.upper, cell.prefix_cost + (
            self.tails[cell.group].cost if self.ready else 0)) for cell in self.cells]

    def bounds(self):
        costs = [row[2] for row in self.profile()]
        return min(costs), max(costs)


def overlaps(left, right):
    """Intersect two complete ordered partitions without inventing state pairs."""
    index = following = 0
    while index < len(left) and following < len(right):
        a, b = left[index], right[following]
        lower, upper = max(a.lower, b.lower), min(a.upper, b.upper)
        if lower <= upper:
            yield lower, upper, a, b
        if a.upper <= b.upper:
            index += 1
        else:
            following += 1


class PairedCostProfile:
    """Exact paired extrema over one common initial scalar interval."""

    def __init__(self, maximum, lower, upper, initial_a=0, initial_b=0):
        self.left = CostProfile(maximum, lower, upper, initial_a)
        self.right = CostProfile(maximum, lower, upper, initial_b)
        self.offsets = None
        self.range_groups = 0
        if self.left.ready:
            self._prepare()

    def _prepare(self):
        offsets = {}
        for _, _, a, b in overlaps(self.left.cells, self.right.cells):
            key = a.group, b.group
            difference = a.prefix_cost - b.prefix_cost
            lowest, highest = offsets.get(key, (difference, difference))
            offsets[key] = min(lowest, difference), max(highest, difference)
        if len(offsets) > 16:
            raise ValueError("The paired terminal-state bound failed")
        self.offsets = offsets

    def append(self, left, right):
        # Validate both before advancing either reference trace.
        for profile, step in ((self.left, left), (self.right, right)):
            if not isinstance(step, Step) or step.observation > profile.maximum:
                raise ValueError("Both disclosed observations must lie inside the grid")
        self.left.append(left)
        self.right.append(right)
        if self.offsets is None and self.left.ready:
            self._prepare()

    def bounds(self):
        if self.offsets is None:
            values = [a.prefix_cost - b.prefix_cost
                      for _, _, a, b in overlaps(self.left.cells, self.right.cells)]
            self.range_groups += len(values)
            return min(values), max(values)
        minima, maxima = [], []
        for (a, b), (lower, upper) in self.offsets.items():
            correction = self.left.tails[a].cost - self.right.tails[b].cost
            minima.append(lower + correction)
            maxima.append(upper + correction)
            self.range_groups += 1
        return min(minima), max(maxima)
