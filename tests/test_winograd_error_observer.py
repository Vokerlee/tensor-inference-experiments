"""Both tile algorithms project errors into the same spatial output region."""

from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from linear_error_sketch import observe
from winograd_error_observer import (
    prepare,
    evaluate,
    subtile_inputs,
    flatten_source,
    flatten_patches,
    restore_products,
)


@pytest.mark.parametrize("tile", [2, 4])
@pytest.mark.parametrize("format", ["pot", "linear"])
def test_fp64_projection_matches_direct_common_spatial_reference(tile, format):
    generator = torch.Generator().manual_seed(60704)
    weight = torch.randn(5, 3, 3, 3, generator=generator)
    patches = torch.randn(2, 3, 6, 6, generator=generator, dtype=torch.float64)
    projection = torch.randn(5, 4, 4, 3, generator=generator, dtype=torch.float64)
    prepared = prepare(weight, projection, tile=tile, format=format)
    source = subtile_inputs(patches, tile, dtype=torch.float64)
    low = source.round(decimals=2)
    weights = prepared.weights
    q = (
        weights.codes.double().reshape(source.shape[0], -1, 256, 5)
        * weights.scales.double()[:, :, None]
    ).reshape(source.shape[0], -1, 5)[:, :3]
    candidate = restore_products(low @ q, tile)
    reference = functional.conv2d(patches, weight.double())
    expected = torch.einsum("mnhw,nhwr->mr", candidate - reference, projection)
    actual, _ = observe(
        flatten_source(low - source, tile),
        flatten_patches(patches),
        prepared.observer(torch.float64),
    )
    torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-10)


@pytest.mark.parametrize("tile", [2, 4])
def test_actual_integer_candidate_exposes_common_geometry_and_work(tile):
    generator = torch.Generator().manual_seed(60705)
    weight = torch.randn(5, 3, 3, 3, generator=generator)
    patches = torch.randn(2, 3, 6, 6, generator=generator)
    projection = torch.ones(5, 4, 4, 2)
    prepared = prepare(weight, projection, tile=tile)
    result, residual, stats = evaluate(patches, prepared)
    assert result.shape == (2, 5, 4, 4)
    assert residual.shape == (2, (64 if tile == 2 else 36) * 3)
    assert stats["integer_partial_vectors"] == (128 if tile == 2 else 72)


def test_bf16_control_counts_its_own_k128_work_and_partial_n_window():
    from winograd_error_observer import evaluate_bf16

    patches = torch.ones(2, 129, 6, 6)
    weights = torch.full((129, 129, 3, 3), 0.125)
    result, stats = evaluate_bf16(patches, weights)
    assert result.shape == (2, 129, 4, 4)
    assert torch.isfinite(result).all()
    assert stats["K"] == 128
    assert stats["bf16_partial_vectors"] == 36 * 2 * 2 * 2
    assert stats["bf16_weight_payload_bytes"] == 36 * 256 * 129 * 2
