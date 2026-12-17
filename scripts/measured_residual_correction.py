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
    cross_squared: np.ndarray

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



    def safe_fraction(self, residual):
        """Largest fraction up to one guaranteed not to worsen the error."""
        measured = self.basis.T @ residual
        remaining = max(0., float(residual@residual) - float(measured@measured))
        known = self.response @ measured
        observed_energy = float(known@known)
        cross = max(0., float(measured @ self.cross_squared @ measured))
        if observed_energy == 0:
            return 0.
        return float(np.clip(2 - 2*np.sqrt(remaining*cross)/observed_energy, 0., 1.))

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
    cross = response.T @ (covariance-response@response.T) @ response
    return PreparedCorrection(basis, response, cap, multipliers, matrices, cross)



def nullspace_witness(matrix, right, probes):
    """Test whether any observed direction belongs to the receiver row space."""
    outside = probes - right @ (right.T @ probes)
    eigen = np.linalg.eigvalsh(outside.T @ outside)
    intersection = int(np.count_nonzero(eigen < 1e-9))
    response = matrix @ probes
    coefficients = outside @ response.T
    weights = np.einsum("ij,ij->j", coefficients, coefficients)
    largest = int(np.argmax(weights))
    if weights[largest] <= 1e-20 * np.linalg.norm(matrix, "fro")**2:
        witness = None
    else:
        residual = coefficients[:,largest] / np.sqrt(weights[largest])
        before = matrix @ residual
        after = before - response @ (probes.T @ residual)
        before_energy, after_energy = (float(e @ e) for e in (before,after))
        assert before_energy < after_energy*1e-8
        witness = dict(source_energy=float(residual@residual), before=before_energy,
                       after=after_energy, output_lane=largest)
    return dict(intersection=intersection, least_outside_energy=float(eigen[0]), witness=witness)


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
                        step = program.safe_fraction(residual)
                        assert 0. <= step <= 1.
                        updated = exact - step*known
                        assert float(updated@updated) <= exact_energy + 1e-9
                        checked += 1
                    optimal = prepare(matrix, basis[:, :rank]).unresolved_cap
                    necessary = energy_values[rank] if rank < len(energy_values) else 0.
                    np.testing.assert_allclose(optimal, necessary, rtol=2e-9, atol=2e-9)
    matrix = np.array(((1., 0.),))
    right = singular_basis(matrix)
    assert nullspace_witness(matrix, right, right)["witness"] is None
    probe = np.full((2, 1), 2.0**-.5)
    check = nullspace_witness(matrix, right, probe)
    assert check["intersection"] == 0
    np.testing.assert_allclose(check["witness"]["after"], .25)
    return checked + 2
