"""Observe the error directly instead of subtracting rounded large products."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from linear_error_sketch import observe, prepare, prepare_matmul


def test_fp64_joint_error_matches_complete_product_projection():
    generator = torch.Generator().manual_seed(60703)
    original = torch.randn(19, 13, generator=generator, dtype=torch.float64)
    quantized = original.round(decimals=2)
    source = torch.randn(7, 19, generator=generator, dtype=torch.float64)
    low = source.round(decimals=1)
    projection = torch.randn(13, 4, generator=generator, dtype=torch.float64)
    prepared = prepare_matmul(original, quantized, projection, dtype=torch.float64)
    actual, stats = observe(low - source, source, prepared)
    expected = (low @ quantized - source @ original) @ projection
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    assert stats["runtime_scalar_multiplications"] == 7 * 38 * 4
    assert stats["coefficient_bytes"] == 38 * 4 * 8


def test_bf16_metadata_preserves_a_small_coefficient_error_lost_by_naive_projection():
    original = torch.ones(1, 1, dtype=torch.float64)
    quantized = original + 2.0**-10
    projection = torch.ones(1, 1, dtype=torch.float64)
    source = torch.ones(1, 1)
    prepared = prepare_matmul(original, quantized, projection, dtype=torch.bfloat16)
    result, _ = observe(torch.zeros_like(source), source, prepared)
    naive = (
        source @ (quantized @ projection).bfloat16().float()
        - source @ (original @ projection).bfloat16().float()
    )
    assert naive.item() == 0
    assert result.item() == 2.0**-10


def test_transformed_and_spatial_feature_dimensions_can_differ():
    receiving = torch.ones(16, 2)
    delta = torch.ones(9, 2)
    prepared = prepare(receiving, delta, dtype=torch.bfloat16)
    result, _ = observe(torch.ones(3, 16), torch.ones(3, 9), prepared)
    assert torch.equal(result, torch.full((3, 2), 25.0))


def test_a_small_rank_observation_is_not_a_full_output_certificate():
    original = torch.zeros(2, 2)
    quantized = torch.eye(2)
    projection = torch.tensor([[1.0], [0.0]])
    source = torch.tensor([[0.0, 1.0]])
    prepared = prepare_matmul(original, quantized, projection)
    result, _ = observe(torch.zeros_like(source), source, prepared)
    assert result.item() == 0
    assert torch.linalg.vector_norm(source @ quantized).item() == 1


def test_invalid_metadata_and_input_are_rejected():
    with pytest.raises(ValueError):
        prepare(torch.ones(2, 1), torch.ones(2, 2))
    prepared = prepare(torch.ones(2, 1), torch.ones(2, 1))
    with pytest.raises(ValueError):
        observe(torch.ones(1, 3), torch.ones(1, 2), prepared)
