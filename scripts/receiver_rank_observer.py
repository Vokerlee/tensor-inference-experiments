"""Numerical geometry of rank-limited observations of a receiving residual."""

from math import ceil

import numpy as np


RANKS = (0, 1, 2, 4, 8, 16, 32, 64, 96, 128)
BLOCK_RANKS = (1, 2, 4, 8, 16, 32)
DUAL_EXPONENTS = (1, 3, 5, 8)
DUAL_FACTORS = (1.25, 2.0, 4.0, 16.0)


def image_spectrum(operator):
    covariance = operator @ operator.T
    values, left = np.linalg.eigh(covariance)
    return np.maximum(0.0, values[::-1]), left[:, ::-1]


def canonical(operator, errors, ranks=RANKS):
    """Sharp solution over a residual sphere with exact leading directions."""
    full_spectrum, left = image_spectrum(operator)
    spectrum = full_spectrum
    diagonal = np.sqrt(spectrum)
    active = diagonal > diagonal[0] * np.sqrt(np.finfo(float).eps) if len(diagonal) else diagonal > 0
    right = (left[:, active].T @ operator) / diagonal[active, None]
    diagonal = diagonal[active]
    spectrum = spectrum[active]
    observed = errors @ right.T
    energy = np.einsum("ij,ij->i", errors, errors)
    projection_energy = np.cumsum(np.square(observed), axis=1)
    image_energy = np.cumsum(np.square(observed * diagonal), axis=1)
    observed_ladder = {}
    for rank in ranks:
        actual = min(rank, len(diagonal))
        residual = energy if not actual else np.maximum(0.0, energy - projection_energy[:, actual - 1])
        known = np.zeros_like(energy) if not actual else image_energy[:, actual - 1]
        floor = full_spectrum[actual] if actual < len(full_spectrum) else 0.0
        observed_ladder[rank] = dict(bound=known + floor * residual, zero_message=floor * energy, actual=actual)
    return spectrum, right, observed_ladder


def groups(observations, width, rank, signs):
    """Observe one signed sum per disjoint contiguous block."""
    boundaries = np.linspace(0, width, rank + 1, dtype=int)
    lengths = np.diff(boundaries)
    assert np.all(lengths > 0)
    normalized = np.sqrt(lengths)
    inner = observations[:, boundaries[:-1]:boundaries[-1]] * signs
    return np.add.reduceat(inner, boundaries[:-1], axis=1) / normalized


def side_information(operator, errors, rank, signs):
    """Finite trust-region dual for the residual unseen by block sums."""
    width = operator.shape[1]
    observed = groups(errors, width, rank, signs)
    response = groups(operator, width, rank, signs)
    lower_norm = np.einsum("ij,ij->i", observed, observed)
    full_norm = np.einsum("ij,ij->i", errors, errors)
    unseen_norm = np.maximum(0.0, full_norm - lower_norm)

    original = operator @ operator.T
    slack = response @ response.T
    spectrum, left = np.linalg.eigh(original - slack)
    # This is a numerical diagnostic for a real-valued map. Small
    # guard here only protects the algebraic PSD subtraction in FP64.
    radius = np.finfo(float).eps * max(operator.shape) * np.linalg.norm(original, ord="fro")
    spectrum = np.maximum(0.0, spectrum + radius)
    known = observed @ (left.T @ response).T
    known_energy = np.einsum("ij,ij->i", known, known)
    ceiling = spectrum[-1]
    lambdas = [ceiling * (1 + 2.0**(-k)) for k in DUAL_EXPONENTS]
    lambdas.extend(ceiling * k for k in DUAL_FACTORS)
    if ceiling == 0:
        dual = triangle = known_energy
    else:
        single = np.asarray(lambdas)
        factors = single[:, None] / (single[:, None] - spectrum[None, :])
        dual = np.min(np.square(known) @ factors.T + unseen_norm[:, None] * single, axis=1)
        triangle = np.square(np.sqrt(known_energy) + np.sqrt(ceiling * unseen_norm))
    # A matrix of size r*r per lambda can be prepared from the
    # receiving response. This count excludes arithmetic done offline.
    return dict(bound=np.minimum(dual, triangle), triangle=triangle, actual=rank,
                selection_madds=(len(lambdas) + 1) * rank**2 + 1,
                dual_selection_madds=len(lambdas) * rank**2)


def packet_energy(observer, errors, widths):
    """Compile block-diagonal weighted norm bounds from static weights."""
    starts = np.concatenate(((0,), np.cumsum(widths)))
    assert starts[-1] == observer.shape[1]
    submatrices = [observer[:, a:b] for a, b in zip(starts[:-1], starts[1:], strict=True)]
    covariance = np.stack([piece @ piece.T for piece in submatrices])
    packet_max = np.maximum(0.0, np.linalg.eigvalsh(covariance)[:, -1])
    max_value = float(packet_max.max())
    weights = np.maximum(packet_max / max_value, 2.0**-32) if max_value else np.ones_like(packet_max)
    packet_norms = np.add.reduceat(np.square(errors), starts[:-1], axis=1)
    profiles = []
    for power in (0.0, 0.5, 1.0, 2.0):
        w = weights ** power
        ceiling = np.linalg.eigvalsh((covariance / w[:, None, None]).sum(axis=0))[-1]
        profiles.append(float(max(0.0, ceiling)) * w)
    coefficients = np.stack(profiles)
    bounds = packet_norms @ coefficients.T
    return dict(bound=np.min(bounds, axis=1), uniform=bounds[:, 0], actual=len(widths),
                arithmetic=observer.shape[1] + coefficients.size, static_bytes=4 * coefficients.size)


def meters(mode, rank, width, out_lanes, selection=0):
    """Optimistic receiver work and packed coefficient storage coordinates."""
    if mode == "canonical":
        scalars = width * rank + width + rank
        metadata = 2 * width * rank + 4 * (rank + 1)
    else:
        scalars = width + (width - rank) + selection
        metadata = 4 * (rank**2 + rank + 1) + (ceil(width / 8) if mode == "signed" else 0)
    return dict(scalar_operations=scalars, static_coefficient_bytes=metadata,
                observation_values=rank + 1, output_lanes=out_lanes)


def controls():
    checked = 0
    rng = np.random.default_rng(20261217)
    for n, k in ((3, 5), (5, 3), (4, 4), (5, 12)):
        m = rng.normal(size=(n, k))
        residuals = rng.normal(size=(32, k))
        truth = np.einsum("ij,ij->i", residuals @ m.T, residuals @ m.T)
        spectrum, _, ladder = canonical(m, residuals, tuple(range(min(n, k) + 1)))
        for rank, record in ladder.items():
            assert np.all(truth <= record["bound"] + 1e-10)
            checked += len(truth)
            if rank:
                assert np.all(record["bound"] <= ladder[rank - 1]["bound"] + 1e-10)
        assert np.allclose(ladder[min(n, k)]["bound"], truth)
        middle = k // 2
        packets = packet_energy(m, residuals, (middle, k - middle))
        assert np.all(truth <= packets["bound"] + 1e-10)
        assert np.all(packets["bound"] <= packets["uniform"] + 1e-10)
        checked += len(truth)
        for rank in (1, 2, 3):
            for signs in (np.ones(k), np.where(rng.normal(size=k) >= 0, 1.0, -1.0)):
                record = side_information(m, residuals, rank, signs)
                assert np.all(truth <= record["bound"] + 1e-10)
                checked += len(truth)
    # Fixed spectrum: the dominant direction is invisible until an
    # observer resolves it, while a split into the smaller directions
    # gives no improvement on the prescribed norm-only uncertainty set.
    m = np.diag((8.0, 5.0, 1.0))
    _, _, ladder = canonical(m, np.array([[0.0, 0.0, 1.0]]), (0, 1, 2, 3))
    assert tuple(record["bound"][0] for record in ladder.values()) == (64, 25, 1, 1)
    assert sum(record["actual"] for record in ladder.values()) == 6
    return checked
