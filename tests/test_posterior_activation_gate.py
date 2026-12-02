"""Check real-product bounds independently against actual receiving products."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from posterior_activation_gate import accept, observe, prepare_norms, source_error_norms


@pytest.mark.parametrize("shape", [(128, 17), (256, 128), (768, 37)])
def test_static_bounds_and_selected_complete_window_errors(shape):
    torch.set_num_threads(4)
    generator = torch.Generator().manual_seed(60681)
    weight = torch.randn(*shape, generator=generator, dtype=torch.float64)
    source = torch.randn(7, shape[0], generator=generator, dtype=torch.float64)
    approximate = source.mul(16).round().div(16)
    high = source @ weight
    low = approximate @ weight
    actual = torch.linalg.vector_norm(high - low, dim=1)
    relative = actual / torch.linalg.vector_norm(high, dim=1)
    norms = prepare_norms(weight, spectral_oracle=True)
    for name in ("frobenius", "induced", "gram_gershgorin"):
        assert norms[name] >= norms["spectral_oracle"] * (1 - 1e-12)
        bounds = observe(source_error_norms(source, approximate), norms[name], low)
        assert torch.all(actual <= bounds.absolute * (1 + 1e-12))
        for tolerance in (0.0, 0.01, 0.1, 1.0):
            selected = accept(bounds, tolerance)
            assert torch.all(relative[selected] <= tolerance)


def test_exact_zero_and_cancelled_outputs_have_explicit_contracts():
    error = torch.tensor([0.0, 1.0, 0.1], dtype=torch.float64)
    low = torch.tensor([[0.0], [0.0], [2.0]], dtype=torch.float64)
    bounds = observe(error, 1.0, low)
    assert bounds.relative[0] == 0
    assert bounds.relative[1].isinf()
    assert bounds.relative[2] == pytest.approx(0.1 / 1.9)
    assert accept(bounds, 0.1).tolist() == [True, False, True]
    with_margin = observe(error, 1.0, low, arithmetic_allowance=0.01)
    assert with_margin.relative[0].isinf()
    assert with_margin.relative[2] > bounds.relative[2]


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf"), True])
def test_invalid_tolerance_and_prepared_scalars_rejected(value):
    error = torch.ones(1, dtype=torch.float64)
    low = torch.ones(1, 2, dtype=torch.float64)
    with pytest.raises(ValueError):
        observe(error, value, low)
    with pytest.raises(ValueError):
        accept(observe(error, 1.0, low), value)


def test_mismatched_nonfinite_and_nonphysical_inputs_rejected():
    with pytest.raises(ValueError):
        prepare_norms(torch.ones(3, 129))
    with pytest.raises(ValueError):
        source_error_norms(torch.ones(2, 3), torch.ones(2, 4))
    with pytest.raises(ValueError):
        source_error_norms(torch.tensor([[float("nan")]]), torch.ones(1, 1))
    with pytest.raises(ValueError):
        observe(torch.ones(3), 1.0, torch.ones(2, 3))
