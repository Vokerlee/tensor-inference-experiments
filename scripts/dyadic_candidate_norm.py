"""Bound the norm of the narrowed output before issuing its contraction."""

from dataclasses import dataclass
from math import isqrt, lcm

import numpy as np

from dyadic_packet_ceiling import spectral_ceiling
from dyadic_signed_observer import ceil_sqrt, square_norm


@dataclass(frozen=True)
class CandidateNormEnvelope:
    center_gram: np.ndarray
    bias_term: np.ndarray
    bias_energy: int
    tail_ceiling: int
    common: int

    @classmethod
    def compile(cls, matrix, bias, receiver):
        """Use the same signed-group projection and verified tail cap."""
        response = np.add.reduceat(matrix[:, receiver.order] * receiver.signs, receiver.starts, axis=1)
        lift = (response.astype(object) * np.asarray(receiver.factors, dtype=object)) << receiver.weight_shift
        offset = bias * receiver.common
        return cls(lift.T @ lift, lift.T @ offset, square_norm(offset),
                   receiver.tail_ceiling << (2 * receiver.weight_shift), receiver.common)

    def range(self, group_sums, remaining, bias_lift=0):
        """Return integer radii scaled by common, rounded safely on both sides."""
        center2 = (int(group_sums @ self.center_gram @ group_sums)
                   + (2 * int(group_sums @ self.bias_term) << bias_lift)
                   + (self.bias_energy << (2 * bias_lift)))
        assert center2 >= 0
        radius = ceil_sqrt(self.tail_ceiling * remaining)
        lower = max(0, isqrt(center2)-radius)
        upper = ceil_sqrt(center2)+radius
        return lower, upper


@dataclass(frozen=True)
class SuffixNormEnvelope:
    """Bound completion given a visible prefix and moments of the suffix."""
    order: np.ndarray
    starts: np.ndarray
    signs: np.ndarray
    lift: np.ndarray
    factors: tuple[int, ...]
    common: int
    tail_ceiling: int

    @classmethod
    def compile(cls, matrix, layout, signs, exponent):
        sizes = layout.sizes
        order = np.asarray([lane for group in layout.groups for lane in group])
        starts = np.cumsum((0, *sizes[:-1]))
        common = lcm(*sizes)
        factors = tuple(common // size for size in sizes)
        response = np.add.reduceat(matrix[:, order] * signs[order], starts, axis=1).astype(object)
        lift = response * np.asarray(factors, dtype=object)
        gram = (matrix @ matrix.T).astype(object)
        tail = common * gram - lift @ response.T
        return cls(order, starts, signs[order], lift << exponent, factors, common,
                   spectral_ceiling(tail) << (2 * exponent))

    def range(self, prefix, suffix):
        sums = np.add.reduceat(suffix[self.order] * self.signs, self.starts)
        remaining = self.common * square_norm(suffix) - sum(
            factor * int(value)**2 for factor, value in zip(self.factors, sums, strict=True)
        )
        assert remaining >= 0
        center = prefix * self.common + self.lift @ sums
        center2 = square_norm(center)
        radius = ceil_sqrt(self.tail_ceiling * remaining)
        return max(0, isqrt(center2)-radius), ceil_sqrt(center2)+radius
