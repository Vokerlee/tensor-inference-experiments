"""Stable sixteen-row ordering controls with explicit comparison-network work.

Exact uint64 costs or integer leading-bit ranks enter the same odd-even network.
No timing, circuit area or energy follows from the node/depth inventory.
"""

from functools import lru_cache

import numpy as np


METHODS = ("fixed", "ascending", "leading-bit")


@lru_cache(maxsize=1)
def network():
    comparisons = []

    def merge(start, count, distance):
        stride = distance * 2
        if stride < count:
            merge(start, count, stride)
            merge(start + distance, count, stride)
            comparisons.extend(
                (i, i + distance)
                for i in range(start + distance, start + count - distance, stride)
            )
        else:
            comparisons.append((start, start + distance))

    def sort(start, count):
        if count > 1:
            sort(start, count // 2)
            sort(start + count // 2, count // 2)
            merge(start, count, 1)

    sort(0, 16)
    stages, ready = [], [0] * 16
    for left, right in comparisons:
        level = max(ready[left], ready[right])
        if level == len(stages):
            stages.append([])
        stages[level].append((left, right))
        ready[left] = ready[right] = level + 1
    return tuple(tuple(stage) for stage in stages)


def leading_bits(values):
    """Integer bit lengths: zero ->0; nonzero x ->floor(log2(x))+1."""
    current = values.copy()
    result = np.zeros(values.shape, np.uint8)
    for shift in (32, 16, 8, 4, 2, 1):
        candidate = current >> shift
        selected = candidate != 0
        current = np.where(selected, candidate, current)
        result += selected.astype(np.uint8) * shift
    return result + (values != 0)


def order(costs, method, *, protect_first):
    if (
        method not in ("ascending", "leading-bit")
        or costs.dtype != np.uint64
        or costs.ndim != 2
        or costs.shape[1] != 16
        or np.any(costs >= 2**63)
    ):
        raise ValueError(
            "a sixteen-row ascending/leading-bit uint64 cost below2^63 required"
        )
    indices = np.broadcast_to(np.arange(16, dtype=np.uint8), costs.shape).copy()
    coarse = method == "leading-bit"
    keys = leading_bits(costs).astype(np.uint64) if coarse else costs.copy()
    if protect_first:
        keys[:, 0] = 127 if coarse else 2**63
    for stage in network():
        for left, right in stage:
            a, b = keys[:, left], keys[:, right]
            i, j = indices[:, left], indices[:, right]
            swap = (a > b) | ((a == b) & (i > j))
            # Copies preserve both inputs while writing the two destinations.
            low, high = np.where(swap, b, a), np.where(swap, a, b)
            first, second = np.where(swap, j, i), np.where(swap, i, j)
            keys[:, left], keys[:, right] = low, high
            indices[:, left], indices[:, right] = first, second
    return indices


def inventory(tiles, method):
    if method not in METHODS or tiles < 0:
        raise ValueError("a supported order and nonnegative tile count required")
    active = method != "fixed"
    return dict(
        comparator_evaluations=(
            tiles * sum(len(stage) for stage in network()) if active else 0
        ),
        comparator_key_bits=(7 if method == "leading-bit" else 64) if active else 0,
        comparator_tag_bits=4 if active else 0,
        network_depth=len(network()) if active else 0,
        leading_bit_values=tiles * 16 if method == "leading-bit" else 0,
    )
