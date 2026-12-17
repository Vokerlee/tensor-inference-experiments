"""Verify exact receiving error from pooled energy and positional sums."""

from dataclasses import dataclass
from math import lcm

import numpy as np

from dyadic_packet_ceiling import spectral_ceiling
from dyadic_signed_packet_ceiling import inverse_lift_bound, round_majorant


@dataclass(frozen=True)
class PartitionReceiver:
    order: np.ndarray
    starts: np.ndarray
    signs: np.ndarray
    common: int
    factors: tuple[int, ...]
    center: np.ndarray
    center_denominator: int
    compact: np.ndarray
    compact_shift: int
    tail_ceiling: int
    tail_trace: int
    adverse_axis: np.ndarray
    weight_shift: int

    @classmethod
    def compile(cls, matrix, gram, partition, signs, exponent):
        sizes = partition.sizes
        order = np.asarray([lane for group in partition.groups for lane in group])
        assert np.array_equal(np.sort(order), np.arange(matrix.shape[1]))
        starts = np.cumsum((0, *sizes[:-1]))
        common = lcm(*sizes)
        factors = tuple(common // size for size in sizes)
        responses = np.add.reduceat(matrix[:, order] * signs[order], starts, axis=1).astype(object)
        lift = responses * np.asarray(factors, dtype=object)
        tail = common * gram - lift @ responses.T
        assert min(tail.diagonal()) >= 0
        upper = max(1, spectral_ceiling(tail))
        combined, denominator = inverse_lift_bound(tail, lift, upper, 15, 16)
        compact, shift = round_majorant(combined, 16)
        axis = np.linalg.eigh(tail.astype(np.float64))[1][:, -1]
        return cls(order, starts, signs[order], common, factors, combined, denominator,
                   compact, shift, upper, sum(map(int, tail.diagonal())), axis, exponent)

    def sums(self, residual):
        return np.add.reduceat(residual[self.order] * self.signs, self.starts)

    def bounds(self, residual, energy):
        sums = self.sums(residual)
        remaining = self.common * energy - sum(
            factor * int(value)**2 for factor, value in zip(self.factors, sums, strict=True)
        )
        assert remaining >= 0
        center = int(sums @ self.center @ sums)
        compact = int(sums @ self.compact @ sums) << self.compact_shift
        assert compact >= center >= 0
        tail = 16 * self.tail_ceiling * self.center_denominator * remaining
        denominator = 15 * self.center_denominator * self.common**2
        return {
            "exact": (((15 * center) + tail) << (2 * self.weight_shift), denominator),
            "packed16": (((15 * compact) + tail) << (2 * self.weight_shift), denominator),
        }
