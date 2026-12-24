"""Causal storage on an observation tree with exchangeable activation slots.

Each edge is observed before its service window. Initially a slots are
switchable A slots and C-a are permanently R. A live assignment survives
without address changes within its store. Switches go from A to R.
"""
from dataclasses import dataclass
from typing import NamedTuple


class Window(NamedTuple):
    deaths: int
    to_a: int
    to_r: int
    switches: int
    shared: bool


@dataclass(frozen=True)
class Node:
    inputs: int
    sums: int
    records: int
    children: tuple[tuple[Window, "Node"], ...] = ()


class Bounds(NamedTuple):
    low: tuple[int, int, int]
    high: tuple[int, int, int]

    def accepts(self, h, m):
        return all(l <= z <= r for l, z, r in zip(self.low, (h, m, h + m), self.high))

    def point(self):
        h = self.low[0]
        m = max(self.low[1], self.low[2] - h)
        assert self.accepts(h, m)
        return h, m


def bounds(low, high):
    """Remove redundant slack in the projections on h, m and h+m."""
    l, p, s = low
    u, q, t = high
    s, t = max(s, l + p), min(t, u + q)
    if l > u or p > q or s > t:
        return None
    return Bounds((max(l, s - q), max(p, s - u), s),
                  (min(u, t - p), min(q, t - l), t))


def intersect(left, right):
    if left is None or right is None:
        return None
    return bounds(tuple(map(max, left.low, right.low)),
                  tuple(map(min, left.high, right.high)))


def steps(before, after, service):
    d, u, v, g, shared = service
    births = after.records - before.records + d
    if min(d, u, v, g, births) < 0 or d > before.records:
        raise ValueError("invalid service or cohort")
    limit = min(u, g) if shared else g
    return bounds((0, -d - v, -d - v),
                  (limit, births + u, births + u + (0 if shared else g)))


def predecessor(child, step):
    if child is None:
        return None
    return bounds(tuple(x - y for x, y in zip(child.low, step.high)),
                  tuple(x - y for x, y in zip(child.high, step.low)))


def policy(node, capacity, arguments):
    """Return feasible entry states and a continuation table for each observation."""
    if min(node.inputs, node.sums, node.records, arguments, capacity - arguments) < 0:
        raise ValueError("negative capacity or demand")
    required = node.sums + node.records + arguments - capacity
    result = bounds((0, 0, required),
                    (arguments, node.records, arguments - node.inputs))
    continuations = []
    for edge, child in node.children:
        step = steps(node, child, edge)
        region, subtree = policy(child, capacity, arguments)
        result = intersect(result, predecessor(region, step))
        continuations.append((step, region, subtree))
    return result, continuations


def advance(h, m, continuation):
    """Only call after learning which outgoing edge occurred."""
    step, child, _ = continuation
    offset = (h, m, h + m)
    shifted = bounds(tuple(x + y for x, y in zip(offset, step.low)),
                     tuple(x + y for x, y in zip(offset, step.high)))
    return intersect(shifted, child).point()


def early_messages(k, extra, u, v, g, shared):
    """Minimum message alphabet for unit retags and all k+1 splits."""
    span = extra + u + v + (0 if shared else g) + 1
    return (k + span) // span


def sector_cover(k, extra, u, v, g, shared, sector):
    """Full coverage without early information, with aligned retags."""
    if sector < 1 or k % sector:
        raise ValueError("use complete sectors")
    width = extra + u + v
    if width >= k:
        return True
    price = int(shared)
    gain = sector - price
    if gain == 0:
        return False
    needed = (k - width + gain - 1) // gain
    limit = min(k // sector, g, u if shared else g)
    return needed <= limit and width - (needed - 1) * price >= sector - 1
