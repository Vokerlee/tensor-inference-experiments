"""Compile lane partitions for inexpensive receiver-aware signed sums."""

from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np


@dataclass(frozen=True)
class Partition:
    packets: tuple[tuple[tuple[int, ...], ...], ...]

    @property
    def groups(self):
        return tuple(group for packet in self.packets for group in packet)

    @property
    def sizes(self):
        return tuple(map(len, self.groups))

    def labels(self, width):
        result = np.empty(width, dtype=int)
        for index, group in enumerate(self.groups):
            result[list(group)] = index
        return result


def spectral_scores(columns):
    centered = columns - columns.mean(axis=1, keepdims=True)
    if not np.any(centered):
        return np.zeros(centered.shape[1])
    gram = centered @ centered.T
    axis = np.linalg.eigh(gram)[1][:, -1]
    return axis @ centered


def bank_balanced(scores, indices, window):
    """Take the top half within each physical window with a global quota."""
    windows = {}
    for score, index in zip(scores, indices, strict=True):
        windows.setdefault(index // window, []).append((float(score), index))
    right, odd = [], []
    for local in windows.values():
        ordered = sorted(local, reverse=True)
        half = len(local) // 2
        right.extend(index for _, index in ordered[:half])
        if len(local) % 2:
            odd.append(ordered[half])
    right.extend(index for _, index in sorted(odd, reverse=True)[:len(odd)//2])
    return tuple(sorted(set(indices) - set(right))), tuple(sorted(right))


def split(columns, indices, order, window):
    items = np.asarray(indices)
    if order == "contiguous":
        position = (len(indices) + 1) // 2
        return indices[:position], indices[position:]
    scores = spectral_scores(columns[:, items])
    if order == "bank-balanced":
        return bank_balanced(scores, indices, window)
    result = tuple(index for _, index in sorted(zip(scores, indices, strict=True)))
    position = (len(result) + 1) // 2
    return tuple(sorted(result[:position])), tuple(sorted(result[position:]))


def split_gain(columns, left, right):
    gap = columns[:, left].mean(axis=1) - columns[:, right].mean(axis=1)
    return (len(left) * len(right) / (len(left) + len(right))) * float(gap @ gap)


def compile_partitions(columns, packet_sizes, order, extra_budgets, window=32):
    """Allocate extra group sums by largest trace decrement, using only static columns."""
    starts = np.cumsum((0, *packet_sizes))
    parts = [{tuple(range(start, stop))} for start, stop in zip(starts[:-1], starts[1:], strict=True)]
    proposals = []

    def offer(packet, group):
        if len(group) < 2:
            return
        left, right = split(columns, group, order, window)
        assert left and right and sorted((*left, *right)) == list(group)
        heappush(proposals, (-split_gain(columns, left, right), packet, group, left, right))

    for index, groups in enumerate(parts):
        offer(index, next(iter(groups)))
    result, spent = {}, 0
    for budget in sorted(extra_budgets):
        while spent < budget and proposals:
            _, packet, group, left, right = heappop(proposals)
            parts[packet].remove(group)
            parts[packet].update((left, right))
            offer(packet, left)
            offer(packet, right)
            spent += 1
        result[budget] = Partition(tuple(tuple(sorted(groups)) for groups in parts))
    return result


def worst_window_load(partition, width, window):
    labels = partition.labels(width)
    return max(int(np.bincount(labels[first:first + window]).max()) for first in range(0, width, window))
