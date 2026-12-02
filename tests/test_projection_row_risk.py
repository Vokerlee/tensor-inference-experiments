"""Whole-row upper bounds dominate explicit dense receiving geometry."""

import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from projection_risk_torch import Geometry, current_row_gate, observe_row
from stochastic_projection_risk import prepare_geometry


def test_collapsed_row_bound_dominates_explicit_gated_matrix_quadratic_bound():
    generator = np.random.default_rng(763)
    weight = generator.normal(size=(257, 129)) / 9
    gate = torch.from_numpy(generator.normal(size=129)).float().bfloat16()
    source = torch.from_numpy(generator.normal(size=(3, 257))).float().bfloat16()
    residual = torch.from_numpy(generator.normal(size=(3, 129))).float().bfloat16()
    geometry = Geometry.from_numpy(prepare_geometry(weight), "cpu")
    collapsed = current_row_gate(geometry, gate)
    observed = observe_row(source, residual, geometry, collapsed)
    receiving = weight * gate.float().numpy()[None, :]
    for row in range(len(source)):
        proxy = observed.scales[row].numpy().repeat(256)[:257] ** 2 / 4
        proxy *= observed.active[row].numpy().repeat(256)[:257]
        matrix = np.sqrt(proxy)[:, None] * receiving
        trace = float(np.sum(matrix * matrix))
        spectral = float(np.linalg.norm(matrix, ord=2) ** 2)
        exact = (
            1.0625 * (2 * trace + 3 * math.log(1024) * spectral)
            + 17 * 257 * spectral / 2**32
        )
        assert observed.bound_squared[row, 0].item() >= exact
    assert observed.bound_squared.shape == observed.residual_squared.shape == (3, 1)
    np.testing.assert_allclose(
        observed.residual_squared[:, 0].numpy(),
        np.square(residual.float().numpy().astype(np.float64)).sum(axis=1),
    )


def test_zero_gate_and_zero_source_have_zero_contribution_without_random_draws():
    weight = np.ones((3, 129))
    geometry = Geometry.from_numpy(prepare_geometry(weight), "cpu")
    source = torch.ones((2, 3), dtype=torch.bfloat16)
    residual = torch.zeros((2, 129), dtype=torch.bfloat16)
    zero_gate = current_row_gate(geometry, torch.zeros(129, dtype=torch.bfloat16))
    zero_source = observe_row(
        torch.zeros_like(source),
        residual,
        geometry,
        current_row_gate(geometry, torch.ones(129, dtype=torch.bfloat16)),
    )
    for observed in [observe_row(source, residual, geometry, zero_gate), zero_source]:
        assert not observed.bound_squared.any()
        assert observed.accept(0).all()
