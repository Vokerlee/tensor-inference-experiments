"""Spatial mapping must preserve boundaries, bias and selected-region masks."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_bilinear_convolution import convolution
from paired_bilinear_runtime import prepare
from flat_bilinear_convolution import (
    convolution as flat_convolution,
    prepare as flat_prepare,
)
from scaled_winograd import convolution as f2_convolution, prepare as f2_prepare
from symbolic_fourier_46 import sfc4_46


@pytest.mark.parametrize("mode", ["f2", "sfc46"])
@pytest.mark.parametrize("padding", [0, 1])
def test_spatial_tails_bias_and_batching_match_forced_controls(mode, padding):
    generator = torch.Generator().manual_seed(62722)
    values = torch.randn(2, 17, 7, 9, generator=generator)
    weight = torch.randn(7, 17, 3, 3, generator=generator)
    bias = torch.randn(7, generator=generator)
    families = {mode: prepare(weight, family=mode, observer_format=None)}
    actual, stats, decisions = convolution(
        values, families, bias, mode=mode, padding=padding, tile_batch=3
    )
    if mode == "f2":
        expected, _ = f2_convolution(
            values,
            f2_prepare(weight, format="linear", tile=2),
            bias,
            format="linear",
            padding=padding,
            tile_batch=5,
        )
    else:
        expected, _ = flat_convolution(
            values,
            flat_prepare(weight, format="linear", scheme=sfc4_46()),
            bias,
            format="linear",
            padding=padding,
            tile_batch=3,
        )
    assert torch.equal(actual, expected)
    assert len(decisions["selected_sfc46"]) == stats["regions"]
    assert stats["observer"] == {}
    assert stats["maximum_common_output_bytes"] <= 3 * 7 * 4 * 4 * 4
