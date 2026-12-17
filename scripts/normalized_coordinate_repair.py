"""Worst relative RMSNorm error after revealing some reference coordinates."""

from dataclasses import dataclass
from math import sqrt


@dataclass(frozen=True)
class Observed:
    """Visible-coordinate moments and a radius for the unrevealed subspace."""

    channels: int
    epsilon: float
    known_reference_sq: float
    unseen_candidate_sq: float
    unseen_radius_sq: float
    unseen_channels: int

    def gap(self, known_candidate_sq, known_cross, tolerance_sq):
        """Upper bound on (squared error - tolerance_sq * reference energy) / channels.

        Exact in real arithmetic for a positive cross product and at least
        two unseen coordinates. The rounded root bracket is evaluated with
        a separate upper enclosure for the floating-point replay.
        """
        regularizer = self.channels * self.epsilon
        reference_base = self.known_reference_sq + regularizer
        candidate_sq = known_candidate_sq + self.unseen_candidate_sq + regularizer
        candidate_length = sqrt(candidate_sq)
        unseen_length = sqrt(self.unseen_candidate_sq)
        radius = sqrt(self.unseen_radius_sq)
        offset = known_cross + self.unseen_candidate_sq
        delta = unseen_length * radius
        if offset - delta < 0:
            return 4.0
        if self.unseen_channels == 0:
            assert self.unseen_radius_sq == 0 and unseen_length == 0
            return gap_at(reference_base, candidate_sq, known_cross, regularizer, tolerance_sq)
        assert self.unseen_channels >= 2
        if delta == 0:
            reference_sq = reference_base + self.unseen_candidate_sq + self.unseen_radius_sq
            return gap_at(reference_sq, candidate_sq, offset, regularizer, tolerance_sq)

        low = reference_base + (unseen_length - radius)**2
        high = reference_base + (unseen_length + radius)**2
        # The unknown cross is (reference_sq - constant)/2 on the sphere.
        constant = reference_base + self.unseen_candidate_sq + self.unseen_radius_sq - 2*offset
        target = 2*(1-tolerance_sq)*regularizer*candidate_length
        lower = sqrt(low)
        upper = sqrt(high)
        if lower*(low + constant) >= target:
            return gap_at(low, candidate_sq, offset-delta, regularizer, tolerance_sq)
        if upper*(high + constant) <= target:
            return gap_at(high, candidate_sq, offset+delta, regularizer, tolerance_sq)
        for _ in range(38):
            middle = (lower + upper)/2
            if middle*(middle**2 + constant) < target:
                lower = middle
            else:
                upper = middle
        # Each signed term is bounded over the closed root bracket.
        cross = max(0., (lower**2-constant)/2)
        return gap_at(upper**2, candidate_sq, cross, regularizer, tolerance_sq) + 2e-14


def gap_at(reference_sq, candidate_sq, cross, regularizer, tolerance_sq):
    """Use one full inner product and two full squared lengths."""
    return (2-tolerance_sq - regularizer/candidate_sq
            - (1-tolerance_sq)*regularizer/reference_sq
            - 2*cross/sqrt(reference_sq*candidate_sq))


def unit_norm_gain(known_reference_sq, unseen_candidate_sq, unseen_radius_sq):
    """Minimax gain for zero epsilon and a radius below the unseen norm."""
    if not (known_reference_sq > 0 and 0 < unseen_radius_sq < unseen_candidate_sq):
        return 1.
    linear = known_reference_sq + unseen_candidate_sq - unseen_radius_sq
    discriminant = sqrt(linear**2 + 4*known_reference_sq*unseen_radius_sq)
    return 1 + 2*unseen_radius_sq / (linear + discriminant)
