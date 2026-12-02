"""Projection/residual identities and stable positive numerical energy."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_error_model import prepare, predict


def inputs():
    generator = torch.Generator().manual_seed(461203)
    weight = torch.randn(2, 7, 2, dtype=torch.float64, generator=generator)
    difference = torch.randn(2, 7, 2, dtype=torch.float64, generator=generator) * 0.1
    source = torch.randn(2, 3, 7, dtype=torch.float64, generator=generator)
    delta = torch.randn(2, 3, 7, dtype=torch.float64, generator=generator) * 0.01
    return weight, difference, source, delta


def test_two_output_directions_capture_full_error_when_they_span_output_space():
    weight, difference, source, delta = inputs()
    geometry = prepare(weight, difference, 2, dtype=torch.float64)
    expected = (delta @ weight + source @ difference).square().sum(-1)
    torch.testing.assert_close(
        predict(source, delta, geometry).energy, expected, rtol=3e-12, atol=3e-12
    )


def test_rank_zero_is_exact_diagonal_paired_channel_energy():
    weight, difference, source, delta = inputs()
    geometry = prepare(weight, difference, 0, dtype=torch.float64)
    expected = (
        (delta[..., None] * weight[:, None] + source[..., None] * difference[:, None])
        .square()
        .sum((2, 3))
    )
    result = predict(source, delta, geometry)
    torch.testing.assert_close(result.energy, expected, rtol=3e-12, atol=3e-12)
    assert result.projected.shape == (2, 3, 0)
    assert result.work["scalar_multiplications"] == 5 * source.numel()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_degenerate_basis_and_zero_receiving_weights_stay_finite(dtype):
    weight, difference, source, delta = inputs()
    geometry = prepare(
        torch.zeros_like(weight), torch.zeros_like(difference), 2, dtype=dtype
    )
    result = predict(source, delta, geometry)
    assert result.energy.dtype == dtype
    assert torch.count_nonzero(result.energy) == 0
    assert (
        geometry.runtime_metadata_bytes
        == (2 * 2 + 3) * 2 * 7 * torch.empty((), dtype=dtype).element_size()
    )


def test_stored_fp32_factors_evaluate_nonnegative_sum_of_squares():
    weight, difference, source, delta = inputs()
    geometry = prepare(weight, difference, 1, dtype=torch.float32)
    prediction = predict(source, delta, geometry)
    assert torch.isfinite(prediction.energy).all()
    assert (prediction.energy >= 0).all()
    assert prediction.work["prepared_basis_runtime_uses"] == 0


@pytest.mark.parametrize("rank", [True, -1, 3])
def test_invalid_geometry_rank_is_rejected(rank):
    weight, difference, _, _ = inputs()
    with pytest.raises(ValueError):
        prepare(weight, difference, rank)
