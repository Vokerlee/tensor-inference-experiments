"""Exact offline portfolio choices from recorded panel error scores.

This consumes reference errors. It is neither an activation quantizer nor an
online selection policy. Exactness concerns the stored binary64 scores only.
"""

from itertools import combinations
import math


def score_lattice(tables):
    """Represent finite nonnegative scores in one exact power-of-two unit."""
    pairs = []
    for table in tables:
        rows = []
        for row in table:
            converted = []
            for value in row:
                value = float(value)
                if not math.isfinite(value) or value < 0:
                    raise ValueError("finite nonnegative panel scores required")
                converted.append(value.as_integer_ratio())
            rows.append(converted)
        pairs.append(rows)
    denominator = max((d for table in pairs for row in table for _, d in row), default=1)
    exponent = -(denominator.bit_length() - 1)
    encoded = [[[n * (denominator // d) for n, d in row] for row in table] for table in pairs]
    return exponent, encoded


def select_copies(scores, capacity):
    """Minimize panel SSE over at most capacity nominal candidate slots."""
    if not scores or not 1 <= capacity <= len(scores):
        raise ValueError("nonempty candidate bank and valid capacity required")
    panels = len(scores[0])
    if not panels or any(len(row) != panels for row in scores):
        raise ValueError("equal nonempty panel rows required")
    if any(type(value) is not int or value < 0 for row in scores for value in row):
        raise ValueError("nonnegative exact integer scores required")
    best = None
    for count in range(1, capacity + 1):
        for subset in combinations(range(len(scores)), count):
            route = [min(subset, key=lambda j: (scores[j][p], j)) for p in range(panels)]
            total = sum(scores[j][p] for p, j in enumerate(route))
            key = total, count, subset
            if best is None or key < best[0]:
                best = key, route
    key, route = best
    return dict(sse=key[0], subset=list(key[2]), route=route)


def logical_storage(k, panels, bits, slots):
    """Logical per-row code/header/tag bytes; excludes implementation costs."""
    if min(k, panels, bits, slots) < 1:
        raise ValueError("positive dimensions and slot count required")
    return dict(code_bytes=slots * ((k * bits + 7) // 8),
                shared_scale_bytes=4 * ((k + 31) // 32),
                route_bytes=(panels * (slots - 1).bit_length() + 7) // 8)
