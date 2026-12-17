"""Use one signed sum per packet without forming a live output lift."""

from dataclasses import dataclass
from math import lcm

import numpy as np

from dyadic_packet_ceiling import spectral_ceiling


def round_majorant(matrix, bits):
    """Round a symmetric matrix while enlarging it in PSD order."""
    limit = (1 << (bits - 1)) - 1
    largest = max(abs(int(value)) for value in matrix.flat)
    shift = max(0, largest.bit_length() - bits + 1)
    while True:
        unit = 1 << shift
        compact = (matrix + unit // 2) // unit
        error = matrix - unit * compact
        for index, row in enumerate(error):
            correction = -(-sum(abs(int(x)) for x in row) // unit)
            compact[index, index] += correction
        if max(abs(int(x)) for x in compact.flat) <= limit:
            return compact, shift
        shift += 1


def packet_signs(matrix, gram, sizes):
    starts = np.cumsum((0, *sizes[:-1]))
    signs = []
    for size, first, covariance in zip(sizes, starts, gram, strict=True):
        scale = np.asarray(covariance, dtype=np.float64)
        axis = np.linalg.eigh(scale)[1][:, -1]
        response = np.asarray(matrix[:, first:first + size], dtype=np.float64).T @ axis
        signs.extend(np.where(response >= 0, 1, -1).tolist())
    return np.asarray(signs)


@dataclass(frozen=True)
class SignedPacketCeiling:
    starts: np.ndarray
    signs: np.ndarray
    packet_factors: tuple[int, ...]
    denominator: int
    exponents: tuple[int, ...]
    weight_shift: int
    tail_ceiling: int
    center: np.ndarray
    compact_center: np.ndarray
    compact_shift: int

    @classmethod
    def compile(cls, matrix, grams, sizes, exponents, weight_shift):
        starts = np.cumsum((0, *sizes[:-1]))
        signs = packet_signs(matrix, grams, sizes)
        responses = np.add.reduceat(matrix * signs, starts, axis=1).astype(object)
        common = lcm(*sizes)
        factors = tuple(common // size for size in sizes)
        lift = responses * np.asarray(factors, dtype=object)
        tail = np.zeros(grams.shape[1:], dtype=object)
        for index, (gram, power, factor) in enumerate(zip(grams, exponents, factors, strict=True)):
            response = responses[:, index]
            component = common * gram.astype(object) - factor * np.outer(response, response)
            tail += component << -power
        # Rounding and the normalized Schur complement are verified
        # offline; the live check uses only the signed sums and moments.
        upper = max(1, spectral_ceiling(tail))
        combined = lift.T @ (np.eye(tail.shape[0], dtype=object) * (3 * upper) + tail) @ lift
        compact, compact_shift = round_majorant(combined, 16)
        return cls(starts, signs, factors, common, exponents, weight_shift, upper, combined,
                   compact, compact_shift)

    def bounds(self, energies, residual):
        scale = -min(self.exponents)
        sums = np.add.reduceat(residual * self.signs, self.starts)
        tail = tuple(self.denominator * e - f*int(z)**2
                     for e, f, z in zip(energies, self.packet_factors, sums, strict=True))
        assert min(tail) >= 0
        common = 2 * self.tail_ceiling
        denominator = (common * self.denominator**2) << scale
        tail_score = common**2 * sum(value << (power + scale)
                                      for value, power in zip(tail, self.exponents, strict=True))
        center = int(sums @ self.center @ sums)
        compact = int(sums @ self.compact_center @ sums) << self.compact_shift
        assert compact >= center >= 0
        return {
            "signed-packet": (((center << scale) + tail_score) << (2 * self.weight_shift), denominator),
            "signed-packet16": (((compact << scale) + tail_score) << (2 * self.weight_shift), denominator),
        }
