"""Region selection preserves actual padding, outputs, tails and exclusions."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from convolution_regions import _positions, same_bits, sample


def test_parent_temporal_padding_and_module_spatial_padding_are_preserved():
    layer = torch.nn.Conv3d(2, 3, 3, padding=(0, 1, 1), bias=True)
    with torch.no_grad():
        layer.weight.copy_(
            (
                torch.arange(layer.weight.numel()).reshape_as(layer.weight) % 5 - 2
            ).float()
        )
        layer.bias.copy_(torch.tensor([1.0, 0.0, -1.0]))
    values = (torch.arange(2 * 2 * 8 * 9 * 10).reshape(2, 2, 8, 9, 10) % 11 - 5).float()
    output = layer(values)
    row, arrays = sample(layer, values, output, samples=7)
    assert row["complete_regions"] == 2 * 3 * 2 * 2
    assert row["spatial_tail"] == [1, 2] and row["unpaired_frames"] == 0
    assert row["macs"] == output.numel() * 54
    assert arrays["patches"].shape == (7, 2, 4, 6, 6)
    # Integer-valued operands keep these small reference sums exactly FP32.
    replay = functional.conv3d(
        torch.from_numpy(arrays["patches"]), layer.weight, layer.bias
    )
    np.testing.assert_array_equal(replay.detach().numpy(), arrays["native_regions"])
    for i, (b, t, y, x) in enumerate(arrays["positions"]):
        np.testing.assert_array_equal(
            arrays["native_regions"][i],
            output[b, :, t : t + 2, y : y + 4, x : x + 4].detach().numpy(),
        )


def test_sampling_rounds_ties_to_even_without_floating_point_indices():
    assert _positions(6, 3) == [0, 2, 5]
    assert _positions(8, 3) == [0, 4, 7]
    assert _positions(3, 8) == [0, 1, 2]
    assert _positions(1, 8) == [0]


def test_incomplete_regions_preserve_geometry_without_arrays():
    layer = torch.nn.Conv3d(1, 1, 3)
    values = torch.ones(1, 1, 3, 4, 4)
    row, arrays = sample(layer, values, layer(values))
    assert row["eligible"] and row["complete_regions"] == row["samples"] == 0
    assert row["unpaired_frames"] == 1 and arrays == {}


def test_unsupported_convolution_is_counted_but_not_silently_sampled():
    layer = torch.nn.Conv3d(2, 2, 3, stride=2, groups=2)
    values = torch.ones(1, 2, 7, 9, 9)
    row, arrays = sample(layer, values, layer(values))
    assert (
        not row["eligible"]
        and row["macs"]
        == row["output_shape"][2]
        * row["output_shape"][3]
        * row["output_shape"][4]
        * 2
        * 27
    )
    assert "exclusion" in row and arrays == {}


def test_parent_owned_weights_are_optional_but_bias_and_positions_remain():
    layer = torch.nn.Conv3d(1, 2, 3)
    values = torch.ones(1, 1, 4, 6, 6)
    _, arrays = sample(layer, values, layer(values), include_weights=False)
    assert set(arrays) == {"patches", "native_regions", "positions", "bias"}


def test_malformed_geometry_and_settings_are_rejected():
    layer = torch.nn.Conv3d(1, 1, 3)
    values = torch.ones(1, 1, 4, 6, 6)
    output = layer(values)
    for kwargs in (
        {"samples": 0},
        {"samples": True},
        {"tile": (2, 0, 4)},
        {"include_weights": 1},
    ):
        with pytest.raises(ValueError):
            sample(layer, values, output, **kwargs)
    with pytest.raises(ValueError, match="geometry"):
        sample(layer, values, output[:, :, :, :-1])


def test_fp64_is_rejected_instead_of_silently_truncating_the_capture():
    layer = torch.nn.Conv3d(1, 1, 3).double()
    values = torch.ones(1, 1, 4, 6, 6, dtype=torch.float64)
    with pytest.raises(ValueError):
        sample(layer, values, layer(values))


def test_native_repeat_check_distinguishes_zero_sign_and_nan_payloads():
    positive = torch.tensor([0.0], dtype=torch.bfloat16)
    negative = torch.tensor([-0.0], dtype=torch.bfloat16)
    assert torch.equal(positive, negative) and not same_bits(positive, negative)
    assert same_bits(positive, positive.clone())
    assert not same_bits(positive, positive.float())
    nan = torch.from_numpy(np.array([0x7FC00001], np.uint32).view(np.float32))
    other = torch.from_numpy(np.array([0x7FC00002], np.uint32).view(np.float32))
    assert same_bits(nan, nan.clone()) and not same_bits(nan, other)
