"""Verify exact receiving error from pooled energy and positional sums."""

from dataclasses import dataclass
from math import lcm

import numpy as np

from dyadic_packet_ceiling import spectral_ceiling
from dyadic_signed_packet_ceiling import inverse_lift_bound, round_majorant
from ellipsoid_cone import diagonal_quadratic_maximum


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
    diagonal: np.ndarray
    rotation: np.ndarray
    rotated_lift: np.ndarray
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
        return cls.from_lift(order, starts, signs[order], common, factors, lift, tail, exponent)

    @classmethod
    def from_lift(cls, order, starts, signs, common, factors, lift, tail, exponent):
        """Compile a certificate from an exact orthogonal projection."""
        assert min(tail.diagonal()) >= 0
        upper = max(1, spectral_ceiling(tail))
        combined, denominator = inverse_lift_bound(tail, lift, upper, 15, 16)
        compact, shift = round_majorant(combined, 16)
        diagonal, rotation = np.linalg.eigh(tail.astype(np.float64))
        rotated_lift = rotation.T @ lift.astype(np.float64)
        return cls(order, starts, signs, common, factors, combined, denominator,
                   compact, shift, upper, sum(map(int, tail.diagonal())), rotation[:, -1],
                   np.maximum(0., diagonal), rotation, rotated_lift, exponent)

    def sums(self, residual):
        return np.add.reduceat(residual[self.order] * self.signs, self.starts)

    def observe(self, residual, energy):
        sums = self.sums(residual)
        remaining = self.common * energy - sum(
            factor * int(value)**2 for factor, value in zip(self.factors, sums, strict=True)
        )
        assert remaining >= 0
        return sums, remaining

    def bounds(self, sums, remaining):
        center = int(sums @ self.center @ sums)
        compact = int(sums @ self.compact @ sums) << self.compact_shift
        assert compact >= center >= 0
        tail = 16 * self.tail_ceiling * self.center_denominator * remaining
        denominator = 15 * self.center_denominator * self.common**2
        return {
            "exact": (((15 * center) + tail) << (2 * self.weight_shift), denominator),
            "packed16": (((15 * compact) + tail) << (2 * self.weight_shift), denominator),
        }

    def diagnostic(self, sums, remaining, candidate, candidate_energy):
        """Normalize the ellipsoid by the observed norm for the full receiver oracle."""
        if not candidate_energy:
            return None
        scale = (1 << self.weight_shift) / (self.common * np.sqrt(float(candidate_energy)))
        center = (self.rotated_lift @ sums.astype(np.float64)) * scale
        widths = np.sqrt(self.diagonal) * np.sqrt(float(remaining)) * scale
        direction = self.rotation.T @ (np.asarray(candidate, dtype=np.float64) / np.sqrt(float(candidate_energy)))
        return center, widths, direction


def relative_risk(diagnostic, divisor):
    """Full numerical maximum of k²||e||² - ||y-e||² over one shared ellipsoid."""
    center, widths, direction = diagnostic
    factor = divisor**2 - 1
    diagonal = factor * widths**2
    linear = widths * (factor * center + direction)
    constant = factor * (center @ center) + 2 * (direction @ center) - 1
    return diagonal_quadratic_maximum(diagonal, linear, constant, 1.)
