"""A supplied whole-row budget removes residual reads and keeps invalid fallback."""

from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as functional
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from projection_mixed_precision import project
from projection_risk_torch import (
    Geometry,
    current_row_gate,
    encode,
    observe_row,
    source_grid,
)
from rms_norm_statistics import RowSquaredNormLower, normal_square_domain
from stochastic_projection_risk import prepare_geometry


def data():
    source = ((torch.arange(4 * 257).reshape(4, 257) % 43 - 21) / 13).bfloat16()
    weight = torch.full((128, 257), 1 / 32, dtype=torch.bfloat16)
    residual = torch.randn(
        4, 128, generator=torch.Generator().manual_seed(151)
    ).bfloat16()
    geometry = Geometry.from_numpy(prepare_geometry(weight.float().numpy().T), "cpu")
    squares = residual.float().square()
    budget = RowSquaredNormLower.from_mean(
        squares.mean(-1), normal_square_domain(residual.float(), squares), 128
    )
    return source, weight, residual, geometry, budget


class ForbidResidualRead(TorchDispatchMode):
    def __init__(self, source):
        super().__init__()
        self.source = source

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        if any(value is self.source for value in args):
            raise AssertionError("observer read the residual tensor")
        return function(*args, **(kwargs or {}))


def test_producer_observation_never_accesses_residual_values():
    source, _, residual, geometry, budget = data()
    gate = current_row_gate(geometry, torch.ones(128, dtype=torch.bfloat16))
    reference = observe_row(source, residual, geometry, gate)
    with ForbidResidualRead(residual):
        provided = observe_row(source, residual, geometry, gate, residual_budget=budget)
    assert torch.equal(provided.bound_squared, reference.bound_squared)
    assert (provided.residual_squared <= reference.residual_squared).all()
    for tolerance in (0, 0.01, 0.02, 0.05, 0.1):
        assert not (provided.accept(tolerance) & ~reference.accept(tolerance)).any()
    with pytest.raises(AssertionError, match="read the residual"):
        with ForbidResidualRead(residual):
            observe_row(source, residual, geometry, gate)


def test_invalid_domain_forces_fallback_even_when_gate_and_bound_are_zero():
    source, weight, residual, geometry, original = data()
    valid = torch.tensor([True, False, True, True])
    budget = RowSquaredNormLower.from_mean(original.mean, valid, 128)
    gate = current_row_gate(geometry, torch.zeros(128, dtype=torch.bfloat16))
    seed = lambda start: 187 + start
    output, records = project(
        source,
        weight,
        None,
        geometry,
        gate,
        residual,
        mode="adaptive-a8",
        granularity="row-bound",
        row_batch=2,
        seed_for_batch=seed,
        residual_budget=budget,
    )
    expected = torch.empty_like(output)
    for start in range(0, 4, 2):
        values = source[start : start + 2]
        scales, _ = source_grid(values)
        encoded = encode(
            values, scales, generator=torch.Generator().manual_seed(seed(start))
        )
        chosen = torch.where(valid[start : start + 2, None], encoded, values)
        expected[start : start + 2] = functional.linear(chosen, weight)
    assert torch.equal(output.view(torch.int16), expected.view(torch.int16))
    assert [r["selected"][:, 0].tolist() for r in records] == [
        [True, False],
        [True, True],
    ]
    assert sum(r["receiving_macs"] for r in records) == 4 * 257 * 128
    assert sum(r["residual_norm_read_values"] for r in records) == 0
    assert all(r["residual_statistics"] == "producer-rms" for r in records)


def test_producer_budget_cannot_silently_replace_a_panel_contract():
    source, weight, residual, geometry, budget = data()
    with pytest.raises(ValueError, match="whole-row"):
        project(
            source,
            weight,
            None,
            geometry,
            None,
            residual,
            mode="adaptive-a8",
            residual_budget=budget,
        )


def test_budget_row_shape_and_width_must_match_the_receiving_residual():
    source, _, residual, geometry, budget = data()
    gate = current_row_gate(geometry, torch.zeros(128))
    wrong = RowSquaredNormLower(budget.mean, budget.lower, budget.valid, 256)
    with pytest.raises(ValueError, match="producer lower budgets"):
        observe_row(source, residual, geometry, gate, residual_budget=wrong)
