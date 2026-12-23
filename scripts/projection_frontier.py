"""Compare a closed-form program budget with all individual issue orders."""

from collections import defaultdict
from functools import cache
from itertools import product


def ceil_ratio(value: int, divisor: int) -> int:
    return -(-value // divisor)


def programs(rows: int, columns: int, panels: int, inputs: int, sums: int) -> int | None:
    base = columns * panels
    prefix = panels - 1
    discard = rows * prefix - inputs
    missing = rows * columns - sums
    if discard <= 0 or missing <= 0:
        return base

    costs = []
    for early in range(ceil_ratio(discard, prefix), sums // columns + 1):
        repeated = ceil_ratio(discard, early)
        incomplete = ceil_ratio(missing, rows - early)
        full = max(0, columns - 1 - (sums - rows) // early)
        costs.append(repeated * incomplete + full * (panels - repeated))
    return base + min(costs) if costs else None


# A state has one tuple of K cursors per spatial row. Only the row names
# are interchangeable. The current weight label still matters.
Cursors = tuple[tuple[int, ...], ...]
State = tuple[Cursors, tuple[int, int]]
Cost = tuple[int, int, int]  # held inputs, live sums, programs


def dominates(left: Cost, right: Cost) -> bool:
    return all(a <= b for a, b in zip(left, right, strict=True))


def insert(front: set[Cost], entry: Cost) -> None:
    if any(dominates(old, entry) for old in front):
        return
    front.difference_update({old for old in front if dominates(entry, old)})
    front.add(entry)


def exhaustive(rows: int, columns: int, panels: int) -> tuple[set[Cost], int]:
    """Move one update at a time. Never use a group or a switch rule."""

    @cache
    def moves(grid: Cursors):
        arrival = max(map(max, grid))
        active = sum(0 < count < panels for row in grid for count in row)
        edges = []
        for i, row in enumerate(grid):
            if i and grid[i - 1] == row:
                continue
            for j, k in enumerate(row):
                if k == panels:
                    continue
                # A panel can be released at its last use. Lazy arrival
                # postpones advancing the stream until the first request.
                depth = max(arrival, k + 1) - 1
                held = sum(max(0, depth - min(other)) for other in grid)
                at_issue = active + int(k == 0)
                new_row = row[:j] + (k + 1,) + row[j + 1:]
                new = tuple(sorted(grid[:i] + (new_row,) + grid[i + 1:]))
                edges.append(((new, (k, j)), held, at_issue))
        return edges

    initial = (((0,) * columns,) * rows, (-1, -1))
    frontier = {initial: {(0, 0, 0)}}
    states = 0
    for _ in range(rows * columns * panels):
        states += len(frontier)
        following: dict[State, set[Cost]] = defaultdict(set)
        for (grid, weight), costs in frontier.items():
            for node, held, active in moves(grid):
                extra = int(weight != node[1])
                for old_held, old_active, loads in costs:
                    insert(following[node], (max(old_held, held), max(old_active, active), loads + extra))
        frontier = following
        moves.cache_clear()
    return set.union(*frontier.values()), states


def verify_frontier() -> dict:
    checked = 0
    rejected = 0
    states = 0
    mismatches = []
    shapes = []
    for rows, columns, panels in product(range(2, 5), (2, 3), range(2, 5)):
        shape = rows, columns, panels
        if rows * columns > 8 and shape != (3, 3, 2):
            continue
        front, count = exhaustive(*shape)
        states += count
        shapes.append({"size": shape, "states": count})
        for capacity in range(rows * (panels - 1) + 1):
            for slots in range(rows, rows * columns + 1):
                exact = min((l for c, q, l in front if c <= capacity and q <= slots), default=None)
                estimate = programs(*shape, capacity, slots)
                if exact != estimate:
                    mismatches.append([*shape, capacity, slots, exact, estimate])
                rejected += int(exact is None)
                checked += 1
    return {"shapes": shapes, "states": states, "budgets": checked,
            "infeasible": rejected, "mismatches": mismatches,
            "projection": programs(1024, 9, 23, 14394, 4096),
            "fixed_scratch": programs(1024, 9, 23, 14394, 3072)}
