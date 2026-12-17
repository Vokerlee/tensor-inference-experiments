"""Certified receiving bounds from a few signed quantizer-cell intervals."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise

import numpy as np

from dyadic_partition_receiver import PartitionReceiver


def minimum_group_energy(total, free_count, intervals):
    """Minimum squared norm with one sum and box intervals on selected lanes."""
    if not intervals:
        return Fraction(total**2, free_count)
    ends = sorted({value for band in intervals for value in (band.lo, band.hi)})
    edges = [None, *ends, None]
    for lo, hi in pairwise(edges):
        middle = hi - 1 if lo is None else lo + 1 if hi is None else Fraction(lo + hi, 2)
        fixed = free = 0
        for band in intervals:
            if middle < band.lo:
                fixed += band.lo
            elif middle > band.hi:
                fixed += band.hi
            else:
                free += 1
        level = Fraction(total - fixed, free_count + free)
        if (lo is None or level >= lo) and (hi is None or level <= hi):
            chosen = [min(max(level, band.lo), band.hi) for band in intervals]
            assert sum(chosen) + free_count * level == total
            return sum(value**2 for value in chosen) + free_count * level**2
    raise AssertionError("water-fill optimum not found")


def choose_coordinates(matrix, signs, layout, limit):
    """Select large centered column responses, with a round over physical packets."""
    order = matrix.astype(np.float64) * signs
    order /= max(1., float(np.max(np.abs(order))))
    options = []
    for packet in layout.packets:
        ranked = []
        for group in packet:
            values = order[:, list(group)]
            centered = values - values.mean(axis=1, keepdims=True)
            rank = sorted(zip(np.einsum("ij,ij->j", centered, centered), group, strict=True),
                          key=lambda item: (-item[0], item[1]))
            # Keep one unobserved lane in each group.
            ranked.extend(rank[:-1])
        options.append(iter(sorted(ranked, key=lambda item: (-item[0], item[1]))))
    chosen = []
    while len(chosen) < limit and options:
        unfinished = []
        for packet in options:
            head = next(packet, None)
            if head is not None:
                chosen.append(head[1])
                unfinished.append(packet)
                if len(chosen) == limit:
                    break
        options = unfinished
    return tuple(sorted(chosen))


@dataclass(frozen=True)
class SparseIntervalReceiver:
    coordinates: tuple[int, ...]
    groups: tuple[tuple[int, tuple[int, ...]], ...]
    common: int
    center: np.ndarray
    step: int
    tail_ceiling: int
    center_denominator: int
    exponent: int

    @classmethod
    def compile(cls, matrix, gram, layout, signs, exponent, selected):
        labels = {lane: place for place, lane in enumerate(selected)}
        assert len(labels) == len(selected)
        packets, coordinates, groups = [], [], []
        count = len(layout.groups)
        offset = 0
        for packet in layout.packets:
            pieces = []
            offset += len(packet)
            for original_group, group in zip(range(offset-len(packet), offset), packet, strict=True):
                rest = tuple(lane for lane in group if lane not in labels)
                indices = tuple(labels[lane] for lane in group if lane in labels)
                assert rest
                pieces.append(rest)
                groups.append((len(rest), indices))
                row = [0] * (count + len(selected))
                row[original_group] = 1
                for selected_index in indices:
                    row[count + selected_index] = -1
                coordinates.append(row)
                for lane in group:
                    if lane in labels:
                        pieces.append((lane,))
                        row = [0] * (count + len(selected))
                        row[count + labels[lane]] = 1
                        coordinates.append(row)
            packets.append(tuple(pieces))
        refined = type(layout)(tuple(packets))
        base = PartitionReceiver.compile(matrix, gram, refined, signs, exponent)
        lift = np.asarray(coordinates, dtype=object)
        center = lift.T @ base.compact @ lift
        return cls(selected, tuple(groups), base.common, center, base.compact_shift,
                   base.tail_ceiling, base.center_denominator, base.weight_shift)

    def bound(self, sums, squared_energy, selected_intervals):
        assert len(sums) == len(self.groups) and len(selected_intervals) == len(self.coordinates)
        minimum = sum(minimum_group_energy(int(total), count, tuple(selected_intervals[i] for i in indices))
                      for total, (count, indices) in zip(sums, self.groups, strict=True))
        remaining_cap = self.common * squared_energy - (self.common * minimum).__floor__()
        assert remaining_cap >= 0
        point = np.asarray([*(2 * int(z) for z in sums), *(b.lo+b.hi for b in selected_intervals)], dtype=object)
        radii = np.asarray([b.hi-b.lo for b in selected_intervals], dtype=object)
        mapped = self.center @ point
        extent = abs(mapped[len(sums):])
        spread = abs(self.center[len(sums):, len(sums):])
        center_cap4 = int(point @ mapped + 2 * (radii @ extent) + radii @ spread @ radii) << self.step
        assert center_cap4 >= 0
        tail = 16 * self.tail_ceiling * self.center_denominator * remaining_cap
        upper = (15 * center_cap4 + 4 * tail) << (2 * self.exponent)
        divisor = 60 * self.center_denominator * self.common**2
        return upper, divisor
