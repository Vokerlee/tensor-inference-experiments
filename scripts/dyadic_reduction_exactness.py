"""Minimum precision for exact summation under unrestricted reassociation."""

from dataclasses import dataclass


def valuation(magnitude):
    return (magnitude & -magnitude).bit_length() - 1


def significand_width(value):
    magnitude = abs(value)
    return magnitude.bit_length() - valuation(magnitude) if magnitude else 0


@dataclass(frozen=True)
class ExtremalSubsets:
    """A mergeable summary of leaves on a shared exact dyadic lattice."""

    positive: int
    negative: int
    minima: dict[int, int]

    @classmethod
    def observe(cls, values):
        positive = negative = 0
        minima = {}
        for value in values:
            magnitude = abs(int(value))
            if magnitude == 0:
                continue
            if value > 0:
                positive += magnitude
            else:
                negative += magnitude
            order = valuation(magnitude)
            minima[order] = min(magnitude, minima.get(order, magnitude))
        return cls(positive, negative, minima)

    def merge(self, other):
        minima = self.minima.copy()
        for order, magnitude in other.minima.items():
            minima[order] = min(magnitude, minima.get(order, magnitude))
        return ExtremalSubsets(self.positive + other.positive, self.negative + other.negative, minima)

    def required_precision(self):
        """Return exact significand width and a subset attaining that width."""
        positive, negative = self.positive, self.negative
        witnesses = [positive, -negative]
        for magnitude in self.minima.values():
            witnesses.extend((positive - magnitude, -negative + magnitude))
        witness = max(witnesses, key=significand_width)
        return significand_width(witness), witness

    def fits(self, lattice_exponent, precision, minimum_subnormal, maximum_exponent):
        """Check exact finite values, with gradual underflow and numerical zero."""
        if not self.minima:
            return True
        if lattice_exponent + min(self.minima) < minimum_subnormal:
            return False
        peak = max(self.positive, self.negative)
        max_code = (1 << precision) - 1
        offset = maximum_exponent - precision + 1 - lattice_exponent
        in_range = peak <= max_code << offset if offset >= 0 else peak << -offset <= max_code
        return in_range and self.required_precision()[0] <= precision
