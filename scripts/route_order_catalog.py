"""Compile reusable physical frontiers without observing numerical route errors."""

from functools import lru_cache

from route_order_frontier import Point, frontier, solve


@lru_cache(maxsize=256)
def compile_catalog(group, predecessors, service):
    """Retain every label assignment; prune only within a common assignment."""
    return solve(group, predecessors, service, ((0, 0),) * (max(group) + 1), {}, preserve_labels=True)


def apply_costs(compiled, unary, edges):
    """Reattach constant-per-label numerical costs before final dominance."""
    points = []
    for labels, options in compiled["catalog"].items():
        error = sum(row[labels[i]] for i, row in enumerate(unary)) + sum(
            row[2 * labels[i] + labels[j]] for (i, j), row in edges.items())
        points.extend(Point(time, (), error, effort, trace, tuple(resource))
                      for (time, _, effort, *resource), trace in options)
    return frontier(points)
