"""Correct the measured component of a contraction's source residual."""

from dataclasses import dataclass

import numpy as np


RANKS = (1, 4, 16, 32, 64, 96)
FACTORS = (1.01, 1.125, 1.5, 2.0, 4.0, 16.0)


@dataclass(frozen=True)
class PreparedCorrection:
    """Orthonormal source columns and their precomputed receiving images."""

    basis: np.ndarray
    response: np.ndarray
    unresolved_cap: float
    factors: np.ndarray
    table: np.ndarray

    @property
    def directions(self):
        return self.basis.shape[1]

    def observe(self, residual):
        measured = self.basis.T @ residual
        energy = float(residual @ residual)
        remaining = max(0.0, energy - float(measured @ measured))
        image = self.response @ measured
        upper = self.unresolved_cap * remaining
        # Matrix table terms include the measured component if no correction
        # is performed. The corrected bound uses only residual source energy.
        uncorrected = float(np.min(
            self.factors * remaining + np.einsum("i,kij,j->k", measured, self.table, measured)))
        return image, upper, uncorrected


def spectrum(matrix):
    left, values = np.linalg.eigh(matrix @ matrix.T)
    return left, values


def singular_basis(matrix):
    """Derive right directions from the small receiving Gram."""
    values, left = spectrum(matrix)
    assert values[-1] > 0
    active = values > values[-1]*1e-12
    right = (matrix.T @ left[:, active]) / np.sqrt(values[active])
    head = right[:, ::-1]
    return np.linalg.qr(head, mode="reduced")[0]


def sign_basis(width, count, dominant):
    edges = np.linspace(0, width, count+1, dtype=int)
    spans = zip(edges[:-1], edges[1:], strict=True)
    basis = np.zeros((width,count))
    for group, (start, stop) in enumerate(spans):
        basis[start:stop, group] = np.where(dominant[start:stop] >= 0, 1., -1.) / np.sqrt(stop-start)
    return basis


def prepare(matrix, basis):
    np.testing.assert_allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=2e-12)
    covariance = matrix @ matrix.T
    response = matrix @ basis
    values, left = np.linalg.eigh(covariance - response @ response.T)
    # This binary64 diagnostic guards the Gram subtraction and eigensolve.
    # A finite-format implementation still needs outward coefficients.
    slack = 64*np.finfo(float).eps*max(matrix.shape)*np.linalg.norm(covariance, "fro")
    values = np.maximum(0., values + slack)
    cap = float(values[-1])
    modes = left.T @ response
    multipliers = np.asarray(FACTORS)*cap
    assert np.all(multipliers > cap)
    weights = multipliers[:,None] / (multipliers[:,None] - values)
    matrices = np.einsum("ij,ki,im->kjm", modes, weights, modes)
    return PreparedCorrection(basis, response, cap, multipliers, matrices)


def controls():
    checked = 0
    random = np.random.default_rng(12817)
    for lanes, width in ((3, 5), (5, 12), (12, 4), (8, 8)):
        for _ in range(18):
            matrix = random.standard_normal((lanes, width))
            basis = singular_basis(matrix)
            energy_values = np.linalg.svd(matrix, compute_uv=False)**2
            for residual in random.standard_normal((12, width)):
                exact = matrix @ residual
                exact_energy = float(exact @ exact)
                for rank in range(1, min(4, width, lanes) + 1):
                    for probes in (basis[:, :rank], sign_basis(width, rank, basis[:, 0])):
                        program = prepare(matrix, probes)
                        known, corrected, observe_only = program.observe(residual)
                        remaining = exact - known
                        assert float(remaining @ remaining) <= corrected + 1e-9
                        assert exact_energy <= observe_only + 1e-9
                        checked += 1
                    optimal = prepare(matrix, basis[:, :rank]).unresolved_cap
                    necessary = energy_values[rank] if rank < len(energy_values) else 0.
                    np.testing.assert_allclose(optimal, necessary, rtol=2e-9, atol=2e-9)
    return checked
