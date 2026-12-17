"""Compile norm bounds for a linear join of equally shaped residual streams."""

from itertools import combinations
from math import sqrt

import numpy as np


def join_maps(left, right):
    """Coalesce each distinct residual source at the branch and its readouts."""
    return (left, right, tuple((a + b) / 2 for a, b in zip(left, right, strict=True)),
            tuple(b - a for a, b in zip(left, right, strict=True)))


def prepare(maps, spectral):
    if not 1 <= len(maps) <= 4 or any(value.shape != maps[0].shape for value in maps):
        raise ValueError("one to four equally shaped maps required")
    atoms = tuple(spectral(value) for value in maps)
    active = tuple(i for i, cap in enumerate(atoms) if cap > 0)
    stack = spectral(np.concatenate([maps[i] for i in active], axis=1)) if active else 0.
    pairs = {(i, j): (spectral((maps[i] + maps[j]) / 2), spectral((maps[i] - maps[j]) / 2))
             for i, j in combinations(active, 2)}
    return atoms, active, stack, pairs


def preferred_pair(plan):
    """Choose one pair by the bound reduction at unit, orthogonal residuals."""
    atoms, _, _, pairs = plan
    if not pairs:
        return None
    # This score depends on the fixed maps only. Score an exactly shared
    # or opposite map highly on either side of the zero-correlation control.
    return max(pairs, key=lambda edge: sum(atoms[i] for i in edge) - sqrt(2.) * sum(pairs[edge]))


def bounds(plan, squared_norms, crosses):
    atoms, active, stack, pairs = plan
    terms = [cap * sqrt(squared) for cap, squared in zip(atoms, squared_norms, strict=True)]
    separate = sum(terms)
    combined = min(separate, stack * sqrt(sum(squared_norms[i] for i in active)))
    pair_bounds = {}
    for (i, j), cross in crosses.items():
        if (i, j) not in pairs:
            continue
        s = squared_norms[i] + squared_norms[j]
        positive, negative = pairs[i, j]
        if 2 * abs(cross) > s * (1. + 2e-14):
            raise ValueError("pair cross term contradicts the marginal energies")
        pair = positive * sqrt(max(0., s + 2 * cross)) + negative * sqrt(max(0., s - 2 * cross))
        pair_bounds[i, j] = pair
    partial = combined
    for edge, pair in pair_bounds.items():
        partial = min(partial, pair + sum(term for i, term in enumerate(terms) if i not in edge))
    for first, second in combinations(pair_bounds, 2):
        if set(first).isdisjoint(second):
            partial = min(partial, pair_bounds[first] + pair_bounds[second])
    return separate, combined, partial


def gram_factor(gram):
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    assert np.min(eigenvalues) >= -1e-10 * max(1., float(np.max(eigenvalues)))
    return eigenvectors * np.sqrt(np.maximum(0., eigenvalues))


def exact_scalar_radius(maps, gram):
    """Tight fixed-Gram norm of a scalar receiver, in real arithmetic."""
    return float(np.sum(np.linalg.svd(maps @ gram_factor(gram), compute_uv=False)))


def coordinate_radius_floor(maps, gram):
    """Worst orientation along any of the fixed output coordinate directions."""
    matrix = np.stack(maps, axis=-1)
    singular = np.linalg.svd(matrix @ gram_factor(gram), compute_uv=False)
    return float(np.max(np.sum(singular, axis=-1)))


def controls():
    weights = np.array(((1., 0.),))
    same = prepare((weights, weights), lambda a: float(np.linalg.norm(a, 2)))
    opposite = prepare((weights, -weights), lambda a: float(np.linalg.norm(a, 2)))
    assert bounds(same, (1., 1.), {(0, 1): -1.})[-1] == 0.
    assert bounds(opposite, (1., 1.), {(0, 1): 1.})[-1] == 0.
    assert exact_scalar_radius(np.c_[weights.T, weights.T], np.array(((1., -1.), (-1., 1.)))) == 0.
    rng = np.random.default_rng(20261217)
    for _ in range(120):
        maps = rng.integers(-4, 5, size=(4, 3, 5)).astype(float)
        errors = rng.integers(-5, 6, size=(4, 5)).astype(float)
        gram = errors @ errors.T
        observed = {edge: gram[edge] for edge in combinations(range(4), 2)}
        plan = prepare(maps, lambda a: float(np.linalg.norm(a, 2)))
        single = preferred_pair(plan)
        actual = np.linalg.norm(np.einsum('ijk,ik->j', maps, errors))
        unpaired, one, all_pairs = (bounds(plan, np.diag(gram), subset)[-1]
                                    for subset in ({}, {single: observed[single]}, observed))
        assert actual <= all_pairs + 1e-10 and all_pairs <= one + 1e-10 and one <= unpaired + 1e-10
        scalar = maps[:, 0, :].T
        support = exact_scalar_radius(scalar, gram)
        # Construct an attaining orientation from a rectangular polar factor.
        values, basis = np.linalg.eigh(gram)
        compact = basis * np.sqrt(np.maximum(0., values))
        u, _, vt = np.linalg.svd(scalar @ compact, full_matrices=False)
        witness = (u @ vt) @ compact.T
        assert np.allclose(witness.T @ witness, gram)
        assert abs(np.sum(witness * scalar) - support) <= 1e-10
    return 123
