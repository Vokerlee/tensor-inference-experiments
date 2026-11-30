"""Actual convolution propagation, matched controls and software batching invariance."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from integer_winograd import convolution as post_transform_convolution, prepare
from producer_grid_convolution import convolution
from winograd_reference import transform_weights, transforms


@pytest.mark.parametrize("tile", [2, 4])
@pytest.mark.parametrize("floating_control", [False, True])
def test_actual_grid_convolution_matches_exact_integer_source_and_center_filter(tile, floating_control):
    generator = torch.Generator().manual_seed(347)
    values = torch.randint(-1, 2, (2, 5, 5, 7), generator=generator).float()
    weight = torch.zeros(3, 5, 3, 3)
    weight[:, :, 1, 1] = 1
    prepared = prepare(transform_weights(weight, transforms(tile, dtype=torch.float32)), 128)
    result, stats = convolution(values, prepared, tile=tile, tile_batch=3, floating_control=floating_control)
    if tile == 2:
        expected = torch.nn.functional.conv2d(values, weight, padding=1)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
    else:
        # These integer-valued source inputs are exactly representable on the
        # producer and operand grids. Keep the existing quantized-weight error
        # instead of granting an arbitrary tolerance against exact convolution.
        expected, _ = post_transform_convolution(values, prepared, tile=tile, tile_batch=3)
        torch.testing.assert_close(result, expected, rtol=0, atol=1e-5)
    assert stats["source_original_values"] == values.numel()
    assert stats["source_windows"] > 1
    assert stats["integer_partial_vectors"] > 0


def test_source_is_encoded_once_independent_of_window_batching():
    generator = torch.Generator().manual_seed(349)
    values = torch.randn(1, 37, 7, 9, generator=generator)
    weight = torch.randn(3, 37, 3, 3, generator=generator)
    prepared = prepare(transform_weights(weight, transforms(dtype=torch.float32)), 128)
    one, one_stats = convolution(values, prepared, tile_batch=1)
    many, many_stats = convolution(values, prepared, tile_batch=11)
    torch.testing.assert_close(one, many, rtol=1e-6, atol=1e-5)
    for key in ("source_observer_groups", "source_unique_payload_bytes", "source_windows",
                "integer_partial_vectors", "source_values_changed_by_alignment"):
        assert one_stats[key] == many_stats[key]


def test_shifted_grid_changes_quantization_but_preserves_matched_transform_contract():
    generator = torch.Generator().manual_seed(757)
    values = torch.randn(1, 32, 7, 9, generator=generator)
    weight = torch.randn(5, 32, 3, 3, generator=generator)
    prepared = prepare(transform_weights(weight, transforms(dtype=torch.float32)), 128)
    shifted, stats = convolution(values, prepared, spatial=2, origin=-1, working_bits=24)
    control, _ = convolution(values, prepared, spatial=2, origin=-1, floating_control=True)
    regular, _ = convolution(values, prepared, spatial=2, origin=0, working_bits=24)
    torch.testing.assert_close(shifted, control, rtol=0, atol=0)
    assert not torch.equal(shifted, regular)
    assert stats["source_grid_origin"] == -1
    assert stats["source_observer_groups"] == 4 * 5
