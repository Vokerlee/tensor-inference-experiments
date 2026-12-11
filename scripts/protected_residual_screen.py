"""Classical generic and protected-residual controls with asymmetric query costs.

Protected energies are ideal paid adjoint-query answers, not implemented native
queries. A pilot basis uses only its first eight observations; the independent
remaining 55 directions validate its residual. No new trace theorem is claimed.
"""

from dataclasses import dataclass
import math

import numpy as np

from paired_probe_payback import lower_calibration


@dataclass(frozen=True)
class Policy:
    name: str
    rank: int
    pilot: int
    basis: str


POLICIES = (
    Policy('unprotected63', 0, 0, 'none'),
    Policy('unprotected_split55', 0, 8, 'none'),
    *(Policy(f'error_svd_oracle_r{r}', r, 8, 'oracle') for r in (1, 2, 4, 8)),
    *(Policy(f'pilot_basis_r{r}', r, 8, 'pilot') for r in (1, 2, 4, 8)),
)
BUDGETS = (.005, .01, .02, .05)
PROJECTIONS = ('vector_projection_floor', 'array_projection')


def left_basis(matrix, width=8):
    """Offline basis with explicit zero padding for a rank-deficient sketch."""
    u, values, _ = np.linalg.svd(matrix, full_matrices=False)
    cutoff = (values[0] * max(matrix.shape) * np.finfo(float).eps) if len(values) else 0.
    active = min(width, int(np.count_nonzero(values > cutoff)))
    result = np.zeros((matrix.shape[0], width))
    result[:, :active] = u[:, :active]
    return result


def controls(error, observations, radius):
    banks, rows, directions = observations.shape
    if directions != 63 or error.shape[0] != rows or radius.shape != (banks,):
        raise ValueError('Matching fixed63 bank data and full-count radii required')
    oracle = left_basis(error)
    pilot = np.stack([left_basis(bank[:, :8]) for bank in observations])
    protected = np.empty((len(POLICIES), banks))
    observed_upper = np.empty_like(protected)
    for i, policy in enumerate(POLICIES):
        for bank in range(banks):
            if policy.basis == 'oracle':
                q = oracle[:, :policy.rank]
            elif policy.basis == 'pilot':
                q = pilot[bank, :, :policy.rank]
            else:
                q = oracle[:, :0]
            # This answer requires E^T q at runtime. It is not a free statistic.
            protected[i, bank] = float(np.square(q.T @ error).sum())
            observed = observations[bank, :, policy.pilot:]
            residual = observed - q @ (q.T @ observed)
            observed_upper[i, bank] = (float(np.linalg.norm(residual)) + radius[bank]) ** 2
    return dict(oracle_basis=oracle, pilot_basis=pilot, protected_energy=protected,
                residual_observation_upper=observed_upper,
                error_singular_values=np.linalg.svd(error, compute_uv=False))


def decisions(protected, observed_upper, candidate_squared, groups):
    accepted = np.zeros((len(POLICIES), 2, len(BUDGETS), protected.shape[1]), dtype=bool)
    calibration = np.empty((len(POLICIES), 2))
    for i, policy in enumerate(POLICIES):
        count = 63 - policy.pilot
        for risk, delta in enumerate((.01, .01 / groups)):
            lower = lower_calibration(count, delta)
            calibration[i, risk] = lower
            for b, eps in enumerate(BUDGETS):
                target = (eps / (1 + eps)) ** 2 * candidate_squared
                if lower > 0 and target > 0:
                    accepted[i, risk, b] = (
                        protected[i] + observed_upper[i] / lower <= target
                    )
    return accepted, calibration


def costs(shape, full_rows, accepted, *, preparation_fraction=None, additional_program_bytes=0.):
    """Batched full-K scenario; each positive-rank policy pays an adjoint pass.

    The array source projection also pays a changing padded D RHS per group.
    A rejected group needs a later high-weight pass after its adjoint answer.
    Native source/basis casting, vector work and complete port schedule remain
    unvalidated. Vector projection is an explicitly optimistic issue floor.
    """
    m, k, n = shape
    ph, pl, panels = math.ceil(k / 128), math.ceil(k / 256), math.ceil(n / 128)
    scope = full_rows or m
    if scope % m:
        raise ValueError('Whole equal-sized group ownership required')
    groups = scope // m
    preparation = 63 / scope if preparation_fraction is None else preparation_fraction
    high_weight = 2 * ph * 128 * panels * 128
    low_weight = 2 * pl * 256 * panels * 128
    bank_weight = 2 * ph * 128 * 128
    source_weight = 2 * math.ceil(m / 128) * 128 * ph * 128
    baseline = m * ph * panels
    issue = np.empty((len(POLICIES), 2) + accepted.shape[1:])
    program = np.empty(issue.shape + (2,))
    plans = []
    for i, policy in enumerate(POLICIES):
        for mode, name in enumerate(PROJECTIONS):
            source_issue = policy.rank * math.ceil(m / 128) * ph if mode == 1 else 0
            base = pl / ph + 1 / panels + preparation + policy.rank / m + source_issue / baseline
            enabled = base < 1
            selected = accepted[i]
            issue[i, mode] = np.where(selected, base, 1 + base) if enabled else 1.
            if policy.rank:
                dynamic = source_weight if mode == 1 else 0
                lo = (low_weight + bank_weight + np.where(selected, 0, high_weight)) / groups + dynamic
                hi = np.full(selected.shape, (low_weight + bank_weight + high_weight) / groups + dynamic) if groups > 1 else lo
            else:
                dynamic = 0
                lo = (np.where(selected, low_weight - high_weight, low_weight) + bank_weight) / groups
                hi = np.full(selected.shape, (low_weight + bank_weight) / groups) if groups > 1 else lo
            program[i, mode] = np.stack((lo, hi), axis=-1) + additional_program_bytes if enabled else 0.
            plans.append(dict(policy=policy.name, projection=name, enabled=enabled,
                accepted_issue=base, source_projection_issues=source_issue,
                adjoint_issues=policy.rank * ph * panels,
                dynamic_source_program_bytes=dynamic,
                source_projection_scalar_fmas=policy.rank * m * k,
                residual_projection_scalar_fmas=2 * policy.rank * m * (63 - policy.pilot),
                baseline_issues=baseline, groups=groups))
    return issue, program, plans
