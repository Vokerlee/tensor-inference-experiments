"""Place ordered optional phases while preserving all wide operand deadlines."""

from dataclasses import dataclass
from itertools import accumulate


@dataclass(frozen=True)
class Phase:
    beats: int
    release: int
    deadline: int
    gap: int = 0


class IntervalCredit:
    """Residual beat count in each interval after unavoidable protected work."""

    def __init__(self, capacity, protected):
        horizon = len(capacity)
        demand = [[0] * (horizon + 1) for _ in capacity]
        for message in protected:
            assert 0 <= message.ready < message.due <= horizon
            demand[message.ready][message.due] += message.remaining
        supply = tuple(accumulate(capacity, initial=0))
        slack = [[0] * (horizon + 1) for _ in capacity]
        by_deadline = [0] * (horizon + 1)
        for start in range(horizon - 1, -1, -1):
            required = 0
            for end in range(start + 1, horizon + 1):
                by_deadline[end] += demand[start][end]
                required += by_deadline[end]
                slack[start][end] = supply[end] - supply[start] - required
        if any(value < 0 for row in slack for value in row):
            raise ValueError("Protected windows already exceed service.")
        self.slack = slack
        self.horizon = horizon

    def place(self, phases):
        slack = [line.copy() for line in self.slack]
        placements = []
        available = 0
        for phase in phases:
            chunks = []
            remaining = phase.beats
            for tick in range(max(phase.release, available + phase.gap), phase.deadline):
                # Any new unit at tick counts against every containing interval.
                room = min(min(slack[start][tick + 1:]) for start in range(tick + 1))
                sent = min(room, remaining)
                if sent:
                    for start in range(tick + 1):
                        row = slack[start]
                        for end in range(tick + 1, self.horizon + 1):
                            row[end] -= sent
                    chunks.append((tick, sent))
                    remaining -= sent
                    if not remaining:
                        break
            if remaining:
                return None
            if chunks:
                available = chunks[-1][0] + 1
            placements.append(tuple(chunks))
        return tuple(placements)


def mirrored_budget(capacity, protected):
    """Reflect the service calendar and its contiguous protected windows."""
    horizon = len(capacity)
    reflected = tuple(type(job)(job.operand, job.part, horizon - job.due,
                                horizon - job.ready, job.remaining) for job in protected)
    return IntervalCredit(tuple(reversed(capacity)), reflected)


def latest_opening(mirrored, phases):
    """Largest feasible release of the first phase, subject to all absolute windows."""
    horizon = mirrored.horizon
    phases = tuple(phases)
    if not phases or any(p.release >= p.deadline for p in phases):
        return None
    reverse = tuple(Phase(p.beats, horizon - p.deadline,
                          horizon - (p.release if i else max(p.release, p.gap)),
                          phases[i + 1].gap if i + 1 < len(phases) else 0)
                    for i, p in reversed(tuple(enumerate(phases))))
    placed = mirrored.place(reverse)
    if placed is None:
        return None
    assert placed[-1]
    return horizon - 1 - placed[-1][-1][0]


def fixed_credit(capacity, phases):
    """Place phases in unoccupied slots of one already frozen wide schedule."""
    placed = []
    available = 0
    for phase in phases:
        chunks = []
        remaining = phase.beats
        for tick in range(max(phase.release, available + phase.gap), phase.deadline):
            sent = min(capacity[tick], remaining)
            if sent:
                remaining -= sent
                chunks.append((tick, sent))
                if not remaining:
                    break
        if remaining:
            return None
        if chunks:
            available = chunks[-1][0] + 1
        placed.append(tuple(chunks))
    return tuple(placed)
