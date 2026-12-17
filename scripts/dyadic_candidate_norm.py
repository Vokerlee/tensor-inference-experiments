"""Bound the norm of the narrowed output before issuing its contraction."""

from dataclasses import dataclass
from math import isqrt

import numpy as np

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
