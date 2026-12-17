"""Price departures from a forest using topology-only pinned decisions."""

from functools import lru_cache
from itertools import combinations, product
from random import Random

from binary_receiver_cut import cost, cut_labels, gauge, pin
from route_partition_topology import adjacency, connected_parts, forest, partition_edges, partitions


def feedback_vertices(graph):
    """Minimum vertex set to pin so that remaining pair interactions form a forest."""
    n = len(graph)
    for count in range(n):
        for chosen in combinations(range(n), count):
            residual = [neighbors - set(chosen) if i not in chosen else set()
                        for i, neighbors in enumerate(graph)]
            if forest(residual):
                return chosen
    raise AssertionError("deleting all but one vertex yields a forest")


@lru_cache(maxsize=4)
def menu(edges, n):
    graph = adjacency(n, edges)
    options = {labels: {} for labels in product(range(2), repeat=n)}
    layouts = []
    for group in partitions(n):
        count = max(group) + 1
        members = [tuple(i for i, value in enumerate(group) if value == g) for g in range(count)]
        if any(sum(1 for _ in connected_parts(graph, part)) != 1 for part in members):
            continue
        quotient = partition_edges(group, edges)
        pins = feedback_vertices(adjacency(count, quotient))
        need = max(map(len, members))
        for mode in product(range(2), repeat=count):
            labels = tuple(mode[g] for g in group)
            record = options[labels]
            previous = record.get(need)
            if previous is None or len(pins) < previous:
                record[need] = len(pins)
        layouts.append((count, need, quotient, pins))
    return layouts, options


def pinned_cut(unary, pairs, selected):
    best = None
    for fixed in product(range(2), repeat=len(selected)):
        local_rows, local_pairs = unary, pairs
        assignment = dict(zip(selected, fixed, strict=True))
        for i in reversed(selected):
            local_rows, local_pairs = pin(local_rows, local_pairs, i, assignment[i])
        flips, witness = gauge(len(local_rows), local_pairs)
        assert witness is None
        free = iter(cut_labels(local_rows, local_pairs, flips))
        labels = tuple(assignment[i] if i in assignment else next(free) for i in range(len(unary)))
        value = cost(unary, pairs, labels)
        best = value if best is None else min(value, best)
    return best


def controls(edges, n):
    layouts, options = menu(edges, n)
    graph_cases = sorted({(count, quotient, pins) for count, _, quotient, pins in layouts})
    random = Random(20261217)
    for count, quotient, pins in graph_cases:
        unary = [tuple(random.randrange(-5, 6) for _ in range(2)) for _ in range(count)]
        pairs = [(i, j, tuple(random.randrange(-5, 6) for _ in range(4))) for i, j in quotient]
        expected = min(cost(unary, pairs, z) for z in product(range(2), repeat=count))
        assert pinned_cut(unary, pairs, pins) == expected
    return dict(graphs=len(graph_cases), partitions=len(layouts),
                labels={f"{cap}/{pin_count}": sum(any(c <= cap and p <= pin_count for c, p in row.items())
                                                  for row in options.values())
                        for cap, pin_count in product((2, 3, 4, 8), range(3))})
