"""Compile activation lifetimes or late read requests into packet assignments.

A slot has capacity one. Its neighbors are record numbers, not stored values.
The compiler sees only legal reads. No model data, simulation or timing fit.
"""

from collections import Counter, deque
from dataclasses import dataclass
from typing import Sequence

Slots = Sequence[Sequence[int]]


class Matching:
    """Assign left vertices in priority order, retaining every earlier success."""

    def __init__(self) -> None:
        self.left: dict[int, tuple[int, ...]] = {}
        self.owner: dict[int, int] = {}
        self.place: dict[int, int] = {}

    def add(self, key: int, choices: Sequence[int]) -> set[int]:
        """Return the deficient left subset on failure, or augment and return {}."""
        if key in self.left:
            raise ValueError("Repeated left vertex")
        self.left[key] = tuple(choices)
        queue = deque([key])
        reached = {key}
        parent = {}
        while queue:
            u = queue.popleft()
            for v in self.left[u]:
                if v in parent:
                    continue
                parent[v] = u
                if v not in self.owner:
                    while True:
                        u = parent[v]
                        self.owner[v] = u
                        previous = self.place.get(u)
                        self.place[u] = v
                        if u == key:
                            return set()
                        v = previous
                neighbor = self.owner[v]
                if neighbor not in reached:
                    reached.add(neighbor)
                    queue.append(neighbor)
        return reached


def validate(n: int, slots: Slots) -> None:
    if n < 1:
        raise ValueError("Need at least one record")
    for slot in slots:
        if len(set(slot)) != len(slot) or any(i < 0 or i >= n for i in slot):
            raise ValueError("Invalid packet neighborhood")


@dataclass(frozen=True)
class Acquisition:
    tick: int
    slot: int | None


def latest_acquisitions(
    lifetimes: Sequence[tuple[int, int]],
    ticks: Sequence[int],
    slots: Slots,
) -> tuple[Acquisition, ...]:
    """Return one acquisition per lifetime, minimizing occupancy at every cut.

    Each record starts at birth. A readable copy may replace that acquisition
    strictly after birth through the use tick inclusive. A record is live
    after ticks in [acquisition, use). Ties permit consume-before-write.
    """
    validate(len(lifetimes), slots)
    if len(slots) != len(ticks) or any(b > d for b, d in lifetimes):
        raise ValueError("Invalid clock")
    options = [Acquisition(tick, i) for i, tick in enumerate(ticks)]
    eligible = [
        tuple(i for i in slot if lifetimes[i][0] < tick <= lifetimes[i][1])
        for tick, slot in zip(ticks, slots)
    ]
    for i, (birth, _) in enumerate(lifetimes):
        options.append(Acquisition(birth, None))
        eligible.append((i,))
    matching = Matching()
    for j in sorted(range(len(options)), key=lambda a: -options[a].tick):
        matching.add(j, eligible[j])
    return tuple(options[matching.owner[i]] for i in range(len(lifetimes)))


@dataclass(frozen=True)
class FeedbackPlan:
    # Each row of reads gives the packet at each slot, None for idle.
    rank: int
    reads: tuple[tuple[int | None, ...], ...]
    obstructed: tuple[int, ...]


def _color(
    n: int, size: int, modes: int, edges: Counter[tuple[int, int]]
) -> tuple[tuple[int | None, ...], ...]:
    """Complete a bipartite multigraph to a regular one, then peel matchings."""
    order = max(n, size)
    missing_left = [modes] * order
    missing_right = [modes] * order
    for (i, j), count in edges.items():
        missing_left[i] -= count
        missing_right[j] -= count
    graph = [Counter() for _ in range(order)]
    for (i, j), count in edges.items():
        graph[i][j] = count
    spare = (j for j, count in enumerate(missing_right) for _ in range(count))
    for i, count in enumerate(missing_left):
        for _ in range(count):
            graph[i][next(spare)] += 1
    programs = []
    remaining = edges.copy()
    for _ in range(modes):
        matching = Matching()
        for i, neighbors in enumerate(graph):
            if matching.add(i, tuple(neighbors)):
                raise AssertionError("Regular bipartite graph has no perfect matching")
        row = [None] * size
        for i, j in matching.place.items():
            graph[i][j] -= 1
            if not graph[i][j]:
                del graph[i][j]
            if remaining[i, j]:
                remaining[i, j] -= 1
                row[j] = i
        programs.append(tuple(row))
    return tuple(programs)


def feedback_plan(n: int, slots: Slots, modes: int) -> FeedbackPlan:
    """Request-dependent matches omitting disjoint packets, or a failing subset.

    Under the equal alphabet and distinct response cell hypotheses this tests
    attainment of the early-information minimum. Failure does not determine the
    optimum above that minimum.
    """
    validate(n, slots)
    if modes < 1:
        raise ValueError("Need at least one request")
    original = Matching()
    by_packet = [[] for _ in range(n)]
    for j, slot in enumerate(slots):
        original.add(j, slot)
        for i in slot:
            by_packet[i].extend(range(j * modes, (j + 1) * modes))
    rank = len(original.owner)
    copies = Matching()
    # Mandatory copies first. A failed search exhibits a Hall obstruction.
    for layer in range(modes):
        for i in range(n):
            rejected = copies.add(layer * n + i, by_packet[i])
            if rejected and layer < modes - 1:
                return FeedbackPlan(rank, (), tuple(sorted({u % n for u in rejected})))
    edges = Counter((i % n, j // modes) for i, j in copies.place.items())
    programs = _color(n, len(slots), modes, edges)
    return FeedbackPlan(rank, programs, ())

@dataclass(frozen=True)
class StreamPlan:
    """One read program per request plus the pre-request accumulation schedule.

    groups[j][r] is the packet contributing its request-r label to cell j.
    cells[p] counts occupied cells after p inputs. Failure has no occupancy
    profile and reports the packet subset obstructing minimum storage.
    """

    reads: tuple[tuple[int | None, ...], ...]
    groups: tuple[tuple[int, ...], ...]
    cells: tuple[int, ...]
    obstructed: tuple[int, ...]


def stream_plan(order: Sequence[int], slots: Slots, modes: int) -> StreamPlan:
    """Minimize the whole-cell prefix profile at the early final state count.

    The caller must certify the response classes and a common section of
    packet values. Each slot reads at most one original packet after the
    request. There are no earlier accesses to the stored originals.
    """
    n = len(order)
    if sorted(order) != list(range(n)):
        raise ValueError("Production order must cover every packet once")
    validate(n, slots)
    # feedback_plan offers the optional final packet copies in numerical
    # order. Rename packets so its preserved acceptances favor early births.
    position = {i: p for p, i in enumerate(order)}
    renamed = [tuple(position[i] for i in slot) for slot in slots]
    assignment = feedback_plan(n, renamed, modes)
    if assignment.obstructed:
        blocked = tuple(sorted(order[p] for p in assignment.obstructed))
        return StreamPlan((), (), (), blocked)

    # Discard the arbitrary first coloring but preserve its edges. A fresh
    # color per request at a dummy slot pairs the omissions *by birth*.
    edges = Counter(
        (order[p], j)
        for reads in assignment.reads
        for j, p in enumerate(reads)
        if p is not None
    )
    degree = Counter()
    for (i, _), multiplicity in edges.items():
        degree[i] += multiplicity
    occupied = [0]
    omissions = 0
    for i in order:
        if degree[i] == modes - 1:
            edges[i, len(slots) + omissions // modes] += 1
            omissions += 1
        occupied.append((omissions + modes - 1) // modes)

    width = n - assignment.rank
    expanded = _color(n, len(slots) + width, modes, edges)
    reads = tuple(row[:len(slots)] for row in expanded)
    groups = []
    for j in range(len(slots), len(slots) + width):
        group = tuple(row[j] for row in expanded)
        if None in group:
            raise AssertionError("A parity cell must have one contributor per request")
        groups.append(group)
    return StreamPlan(reads, tuple(groups), tuple(occupied), ())
