"""Numerical reachability floor for any rescaling of fixed packet products."""

import numpy as np

from ltx_norm2_lowering_comparison import normal


def relative_floor(parts, bias, reference):
    """Project the normalized reference outside the available linear span."""
    columns = [*parts]
    if np.any(bias):
        columns.append(bias)
    span = np.column_stack(columns)
    target = np.asarray(normal(reference)[0])
    total = float(target @ target)
    if not total:
        return 0.
    # A reduced QR includes the input span even for dependent columns.
    # Any extra columns relax the reachable set and only lower the floor.
    orthogonal, factor = np.linalg.qr(span, mode='reduced')
    assert np.allclose(orthogonal @ factor, span, rtol=2e-10, atol=1e-10)
    residue = target - orthogonal @ (orthogonal.T @ target)
    return max(0., float(residue @ residue) / total - 2e-12)


def controls():
    bias = np.zeros(2, dtype=float)
    assert abs(relative_floor([np.array([1., 0.])], bias, (1., 1.)) - .5) < 1e-10
    assert relative_floor([np.array([1., 0.]), np.array([0., 1.])], bias, (1., 1.)) == 0.
    assert relative_floor([np.array([1., 0.])], np.array([0., 1.]), (1., 1.)) == 0.
    return 3
