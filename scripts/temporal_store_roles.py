"""Five cuts for a two-store trace with one-way changes of bank roles.

The two data directions have separate service quotas. An empty-slot
switch can use a separate lane or share the result-to-argument quota.
One unit is independently assignable. Scratch for exchanges is external.
"""
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import NamedTuple


class Window(NamedTuple):
    to_args: int
    to_results: int
    switches: int
    shared: bool = False


@dataclass(frozen=True)
class Trace:
    inputs: tuple[int, ...]
    partials: tuple[int, ...]
    intervals: tuple[tuple[int, int], ...]
    windows: tuple[Window, ...]

    def __post_init__(self):
        length = len(self.inputs)
        if not length or len(self.partials) != length or len(self.windows) + 1 != length:
            raise ValueError("one service window between each pair of frames")
        if min(self.inputs + self.partials) < 0 or any(min(w[:3]) < 0 for w in self.windows):
            raise ValueError("negative load or service")
        if any(not (0 <= start < end <= length) for start, end in self.intervals):
            raise ValueError("invalid half-open lifetime")


class Region(NamedTuple):
    minimum_args: int
    maximum_dedicated_args: int
    minimum_flexible: int

    def accepts(self, args, flexible):
        # Caller supplies a physical pair 0 <= flexible <= args <= C.
        return (args >= self.minimum_args
                and args - flexible <= self.maximum_dedicated_args
                and flexible >= self.minimum_flexible)


def max_flow(edges, source, sink):
    """Integral augmenting paths for the small reference networks."""
    residual = defaultdict(dict)
    for left, right, cap in edges:
        assert cap >= 0
        residual[left][right] = residual[left].get(right, 0) + cap
        residual[right].setdefault(left, 0)
    value = 0
    while True:
        previous = {source: None}
        work = deque([source])
        while work and sink not in previous:
            left = work.popleft()
            for right, cap in residual[left].items():
                if cap and right not in previous:
                    previous[right] = left
                    work.append(right)
        if sink not in previous:
            return value
        cap = float("inf")
        node = sink
        while node != source:
            parent = previous[node]
            cap = min(cap, residual[parent][node])
            node = parent
        value += cap
        node = sink
        while node != source:
            parent = previous[node]
            residual[parent][node] -= cap
            residual[node][parent] += cap
            node = parent


def region(trace, capacity):
    """Return all feasible physical splits at this capacity, or None."""
    length = len(trace.inputs)
    edges = []
    unary = defaultdict(int)
    switch_cost = defaultdict(int)
    live = [0] * length
    for t, window in enumerate(trace.windows, 1):
        into, out = ("in", t), ("out", t)
        edges.extend([(t, into, window.to_args), (out, t, window.to_results)])
        switch_cost[into if window.shared else t] += window.switches

    for job, (birth, death) in enumerate(trace.intervals):
        def step(t):
            return "track", job, t

        edges.extend([(birth, step(birth), 1), (step(death), death, 1)])
        for t in range(birth, death):
            live[t] += 1
            edges.append((step(t), step(t + 1), 1))
            if t > birth:
                edges.extend([(("in", t), step(t), 1),
                              (step(t), ("out", t), 1)])

    # Lower and upper bounds of the backward arc at a = 0.
    # Their coefficients in a telescope to the two end memberships.
    for t, count in enumerate(live):
        lower = count + trace.partials[t] - capacity
        upper = -trace.inputs[t]
        if lower > upper:
            return None
        edges.append((t + 1, t, upper - lower))
        unary[t + 1] += lower
        unary[t] -= lower

    def cut(first, last, price_switches=False):
        source, sink = "source", "sink"
        graph = list(edges)
        bias = 0
        for node, price in unary.items():
            if price < 0:
                graph.append((source, node, -price))
                bias += price
            elif price:
                graph.append((node, sink, price))
        if price_switches:
            graph.extend((node, sink, price) for node, price in switch_cost.items())
        lock = 1 + sum(cap for _, _, cap in graph)
        for node, include in ((0, first), (length, last)):
            graph.append((source, node, lock) if include else (node, sink, lock))
        return bias + max_flow(graph, source, sink)

    lower = max(0, -cut(False, True))
    upper = min(capacity, cut(True, False))
    needed = max(0, -cut(False, False))
    if (lower > capacity or upper < 0 or needed > capacity
            or cut(True, True) < 0 or cut(False, False, True) < 0):
        return None
    return Region(lower, upper, needed)


def common_split(menus, capacity):
    """Minimize flexible slots over a menu of traces per invocation."""
    if not menus or any(not menu for menu in menus):
        return None
    candidates = sorted({0, *(r.minimum_args for menu in menus for r in menu),
                          *(r.minimum_flexible for menu in menus for r in menu)})
    best = None
    for args in candidates:
        if args > capacity:
            continue
        required, choices = 0, []
        for menu in menus:
            options = [(max(r.minimum_flexible, args - r.maximum_dedicated_args), index)
                       for index, r in enumerate(menu)
                       if r.minimum_args <= args and r.minimum_flexible <= args]
            if not options:
                break
            extra, chosen = min(options)
            required = max(required, extra)
            choices.append(chosen)
        else:
            solution = required, args, tuple(choices)
            if best is None or solution < best:
                best = solution
    return best
