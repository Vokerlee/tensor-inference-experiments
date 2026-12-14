"""Finite interval controllers and explicitly offline preparation-cost controls.

Costs are abstract setup/restoration units, never device cycles or energy.
Numerical source admission and native operand emission are separate contracts.
"""

from dataclasses import dataclass
from typing import Iterable, Literal


@dataclass(frozen=True)
class Interval:
    lower: int
    upper: int

    def __post_init__(self):
        if type(self.lower) is not int or type(self.upper) is not int or self.lower > self.upper:
            raise ValueError("A nonempty integer interval is required")

    def contains(self, point: int) -> bool:
        return self.lower <= point <= self.upper

    def project(self, point: int) -> int:
        return min(max(point, self.lower), self.upper)

    @property
    def median(self) -> int:
        return (self.lower + self.upper) // 2


def checked_request(request: Interval, states: int) -> Interval:
    if type(states) is not int or states < 1:
        raise ValueError("A positive state count is required")
    if not isinstance(request, Interval) or request.lower < 0 or request.upper >= states:
        raise ValueError("The request must lie inside the declared state menu")
    return request


def checked_price(value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("A nonnegative integer abstract price is required")
    return value


class MedianPhases:
    """Online hard service; each step sees only the current request."""

    def __init__(self, states: int, initial: int = 0):
        checked_request(Interval(initial, initial), states)
        self.states = states
        self.resident = initial
        self.intersection: Interval | None = None
        self.phase = 0
        self.switches = 0

    def step(self, request: Interval) -> int:
        checked_request(request, self.states)
        previous = self.intersection
        lower = request.lower if previous is None else max(request.lower, previous.lower)
        upper = request.upper if previous is None else min(request.upper, previous.upper)
        if previous is None or lower > upper:
            self.intersection = request
            self.phase += 1
        else:
            self.intersection = Interval(lower, upper)
        if not self.intersection.contains(self.resident):
            self.resident = self.intersection.median
            self.switches += 1
        return self.resident


class FixedIntervalRental:
    """One fixed-interval rent/buy episode; changing requests are rejected.

    The horizon is deliberately absent. A per-episode guarantee is not a
    guarantee for a sequence whose prepared entry/exit states differ.
    """

    def __init__(self, states: int, request: Interval, initial: int, *, move: int, restore: int):
        self.request = checked_request(request, states)
        checked_request(Interval(initial, initial), states)
        self.resident = initial
        self.move = checked_price(move)
        self.restore = checked_price(restore)
        self.rent_paid = 0
        self.cost = 0
        self.switches = 0
        self.restorations = 0

    def step(self, request: Interval) -> tuple[int, int]:
        if request != self.request:
            raise ValueError("The fixed-interval theorem does not accept a changing request")
        if not request.contains(self.resident):
            if self.restore > 0 and self.rent_paid + self.restore >= self.move:
                self.resident = request.median
                self.cost += self.move
                self.switches += 1
            else:
                self.rent_paid += self.restore
                self.cost += self.restore
                self.restorations += 1
        return self.resident, request.project(self.resident)


@dataclass(frozen=True)
class OfflinePath:
    cost: int
    residents: tuple[int, ...]


def _trace(parents: list[list[int]], end: int) -> tuple[int, ...]:
    result = []
    for row in reversed(parents):
        result.append(end)
        end = row[end]
    return tuple(reversed(result))


def hard_offline(requests: Iterable[Interval], states: int, initial: int = 0, *,
                 metric: Literal["line", "flat"] = "flat") -> OfflinePath:
    """Hindsight diagnostic, not an online selector or hardware cost model."""
    checked_request(Interval(initial, initial), states)
    if metric not in {"line", "flat"}:
        raise ValueError("The transition metric must be declared")
    prices: list[int | None] = [None] * states
    prices[initial] = 0
    parents = []
    for request in requests:
        checked_request(request, states)
        current: list[int | None] = [None] * states
        row = [-1] * states
        for target in range(request.lower, request.upper + 1):
            options = []
            for source, value in enumerate(prices):
                if value is not None:
                    distance = abs(source - target) if metric == "line" else int(source != target)
                    options.append((value + distance, source))
            current[target], row[target] = min(options)
        prices = current
        parents.append(row)
    cost, end = min((value, state) for state, value in enumerate(prices) if value is not None)
    return OfflinePath(cost, _trace(parents, end))


def soft_offline(requests: Iterable[Interval], states: int, initial: int = 0, *,
                 move: int, restore: int) -> OfflinePath:
    """O(states) hindsight update per row, retaining actual predecessor choices."""
    checked_request(Interval(initial, initial), states)
    move, restore = checked_price(move), checked_price(restore)
    prices: list[int | None] = [None] * states
    prices[initial] = 0
    parents = []
    for request in requests:
        checked_request(request, states)
        best, predecessor = min((value, state) for state, value in enumerate(prices) if value is not None)
        current, row = [], []
        for target, stay in enumerate(prices):
            if stay is not None and stay <= best + move:
                value, source = stay, target
            else:
                value, source = best + move, predecessor
            current.append(value + (0 if request.contains(target) else restore))
            row.append(source)
        prices = current
        parents.append(row)
    cost, end = min((value, state) for state, value in enumerate(prices) if value is not None)
    return OfflinePath(cost, _trace(parents, end))
