"""Finite observation models for numerical grouping and resource claims.

Source domains, local witnesses and target prices are supplied, paid inputs.
This module is not a hardware quantizer or an energy measurement.
"""

from fractions import Fraction as F
from itertools import combinations

from quantized_observation_fibres import encode

LEVELS = (F(253, 4), F(127, 2), F(255, 4))
TOLERANCE = F(3, 8)


def decision(source, bound=127, tolerance=TOLERANCE):
    result = encode(source, bound)
    return dict(source=list(map(str, source)), header=result.header,
                decoded=list(map(str, result.decoded)), error=str(result.error),
                failure=result.error > tolerance)


def graph_edges(vertices, mask):
    if type(vertices) is not int or vertices < 1:
        raise ValueError("A positive vertex count is required")
    pairs = tuple(combinations(range(vertices), 2))
    if type(mask) is not int or not 0 <= mask < 1 << len(pairs):
        raise ValueError("The mask must describe a simple labelled graph")
    return tuple(pair for index, pair in enumerate(pairs) if mask >> index & 1)


def cut(edges, labels):
    return sum(labels[left] != labels[right] for left, right in edges)


def bipartite(vertices, edges):
    adjacency = [[] for _ in range(vertices)]
    for left, right in edges:
        adjacency[left].append(right)
        adjacency[right].append(left)
    colours = {}
    for start in range(vertices):
        if start in colours:
            continue
        colours[start] = 0
        pending = [start]
        while pending:
            vertex = pending.pop()
            for other in adjacency[vertex]:
                if other not in colours:
                    colours[other] = 1 - colours[vertex]
                    pending.append(other)
                elif colours[other] == colours[vertex]:
                    return False
    return True


def comparison_upper(vertices, edges, overhead, increment):
    """A ranking bound, without computing Max-Cut or any unknown source."""
    overhead, increment = F(overhead), F(increment)
    if overhead < 0 or increment <= 0:
        raise ValueError("Nonnegative overhead and positive increment required")
    return overhead - (0 if bipartite(vertices, edges) else increment)


def laminar(scopes):
    sets = tuple(map(frozenset, scopes))
    if any(not scope for scope in sets) or len(set(sets)) != len(sets):
        raise ValueError("Distinct nonempty scopes are required")
    return all(not (left & right) or left <= right or right <= left
               for left, right in combinations(sets, 2))


def minimal_uncertain(scopes, possible):
    sets = tuple(map(frozenset, scopes))
    return tuple(index for index, scope in enumerate(sets) if possible >> index & 1
                 and not any(other < scope and possible >> j & 1 for j, other in enumerate(sets)))


def splice(scopes, possible, witnesses, defaults):
    """Combine supplied local witnesses; their acquisition is external work.

    The common quantizer/type and Cartesian source contract must be justified
    by the caller. A tuple alone does not establish those premises.
    """
    if not laminar(scopes):
        raise ValueError("The scope family must be laminar")
    result = list(defaults)
    for index in minimal_uncertain(scopes, possible):
        scope, values = scopes[index], witnesses[index]
        if len(scope) != len(values):
            raise ValueError("One supplied value per local coordinate required")
        for coordinate, value in zip(scope, values, strict=True):
            result[coordinate] = value
    return tuple(result)
