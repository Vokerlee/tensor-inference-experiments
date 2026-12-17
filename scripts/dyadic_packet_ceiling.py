"""Verify exact spectral ceilings for shift-only packet energy profiles."""

from dataclasses import dataclass
from math import ceil

import numpy as np

from dyadic_signed_observer import MAX_INT64


FACTOR_BITS = 20
GRID = 1 << (2 * FACTOR_BITS)
TRIAL_BITS = 24


def spectral_ceiling(gram):
    """Certify a spectral cap using an exact residual of a proposed factor.

    The floating point eigenvalues and factor only propose a certificate.
    Integer products and an absolute row sum bound verify the proposal.
    """
    size = len(gram)
    row_bound = max(sum(abs(int(value)) for value in row) for row in gram)
    if not row_bound:
        return 0
    scale = 1 << max(abs(int(value)) for value in gram.flat).bit_length()
    normal = np.asarray(gram / scale, dtype=np.float64)
    estimate = np.linalg.eigvalsh(normal)[-1]
    trial = ceil((estimate + 2.0**-20) * (1 << TRIAL_BITS))
    try:
        factor = np.linalg.cholesky(np.eye(size) * (trial / (1 << TRIAL_BITS)) - normal)
    except np.linalg.LinAlgError:
        return row_bound
    packed = np.rint(factor * (1 << FACTOR_BITS)).astype(np.int64)
    if int(np.max(np.abs(packed)))**2 * size > MAX_INT64:
        return row_bound
    trial_grid = trial << (2 * FACTOR_BITS - TRIAL_BITS)
    diff = np.eye(size, dtype=object) * trial_grid - (packed @ packed.T).astype(object)
    residual = diff * scale - gram * GRID
    width = max(sum(abs(int(value)) for value in row) for row in residual)
    return min(row_bound, -(-(trial_grid * scale + width) // GRID))


@dataclass(frozen=True)
class PacketCeiling:
    exponents: tuple[int, ...]
    shifts: tuple[int, ...]
    operator_ceiling: int
    scale: int

    @classmethod
    def compile(cls, grams, exponents, weight_shift):
        scale = -min(exponents)
        shifts = tuple(power + scale for power in exponents)
        weighted = sum(gram.astype(object) * (1 << -power)
                       for gram, power in zip(grams, exponents, strict=True))
        cap = spectral_ceiling(weighted) << (2 * weight_shift)
        return cls(exponents, shifts, cap, 1 << scale)

    def bound(self, energies):
        weighted = sum(int(value) << offset for value, offset in zip(energies, self.shifts, strict=True))
        return self.operator_ceiling * weighted, self.scale


def round_energy_up(value, bits):
    discarded = max(0, value.bit_length() - bits)
    unit = 1 << discarded
    return -(-value // unit) * unit


def minimum_bound(bounds):
    selected = None
    for candidate in bounds:
        if selected is None or candidate[0] * selected[1] < selected[0] * candidate[1]:
            selected = candidate
    return selected
