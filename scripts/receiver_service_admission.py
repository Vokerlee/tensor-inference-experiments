"""Short-gate admission for a shared nonpreemptive vector consumer."""

from itertools import islice
from typing import NamedTuple


class CreditDecision(NamedTuple):
    allowed: bool
    reads: int


def issue_credit_gate(begin, duration, slots, next_issue, subsequent, remaining, lookahead):
    """Bound issues before the vector unit can give another credit back.

    The normalization reserves the vector unit through begin+duration,
    inclusive for this check: at its end a following update has not yet
    produced a released credit. The future issue interval is at least one.
    """
    end = begin + duration
    tick = next_issue
    issued = 0
    reads = 0
    if tick > end or remaining == 0:
        return CreditDecision(True, 0)
    if slots >= min(remaining, end - tick + 1):
        return CreditDecision(True, 0)
    issued += 1
    for gap in islice(subsequent, lookahead):
        reads += 1
        tick += gap
        if tick > end:
            return CreditDecision(issued <= slots, reads)
        issued += 1
        if issued > slots:
            return CreditDecision(False, reads)
    unseen = min(remaining - issued, end - tick)
    return CreditDecision(issued + unseen <= slots, reads)


class Plane(NamedTuple):
    tile: int
    number: int
    earliest: int
    duration: int


class InverseLookahead(NamedTuple):
    allowed: bool
    reads: int
    reason: str


def inverse_credit_gate(matrix, horizontal, last, pending, current, vertical,
                        release, duration, planes, stop, lookahead, vertical_cost, recovery=True):
    """Certify one insertion against the declared current-batch calendar.

    The reference and inserted schedules include already committed handoffs.
    All later normalizations are held in both trials. We accept if plane
    acceptance stays equal until both live states agree or the batch ends.
    """
    position = current.tile
    ends = [max(horizontal, vertical) + vertical_cost[current.number // 4],
            max(horizontal, max(vertical, release) + duration) + vertical_cost[current.number // 4]]
    if ends[0] == ends[1]:
        return InverseLookahead(True, 0, "fits-before-update")
    old, new = dict(pending), dict(pending)
    old[position], new[position] = ends
    seen = 0
    for index in range(stop - last - 1):
        if index == lookahead:
            return InverseLookahead(False, seen, "window-end")
        plane = planes[last + index + 1]
        seen += 1
        possible = max(matrix + plane.duration, plane.earliest, horizontal)
        if plane.number % 4 != 3:
            matrix, horizontal = possible, possible + 1
            continue
        time_old = max(possible, old.get(plane.tile, 0) - 1)
        time_new = max(possible, new.get(plane.tile, 0) - 1)
        if time_old != time_new:
            return InverseLookahead(False, seen, "handoff-delay")
        matrix, horizontal = time_old, time_old + 1
        cost = vertical_cost[plane.number // 4]
        ends = [max(horizontal, end) + cost for end in ends]
        old[plane.tile], new[plane.tile] = ends
        if recovery and ends[0] == ends[1] and all(value <= horizontal or value == old[tile]
                                                   for tile, value in new.items()):
            return InverseLookahead(True, seen, "recovered")
    return InverseLookahead(True, seen, "batch-end")
