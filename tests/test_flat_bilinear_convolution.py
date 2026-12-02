"""Bounded full-convolution mapping must match isolated flat-filter patches."""

from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bilinear_filter_reference import evaluate
from flat_bilinear_convolution import convolution, prepare
from symbolic_fourier_46 import sfc4_46


@pytest.mark.parametrize("padding", [0, 1])
@pytest.mark.parametrize("format", ["linear", "pot"])
def test_odd_edges_batches_and_partial_channel_windows_match_patch_oracle(
    padding, format
):
    generator = torch.Generator().manual_seed(461230)
    values = torch.randn(2, 257, 7, 9, generator=generator).bfloat16().float()
    weight = torch.randn(129, 257, 3, 3, generator=generator).bfloat16().float() / 32
    bias = torch.randn(129, generator=generator)
    form = sfc4_46()
    prepared = prepare(weight, format=format, scheme=form)
    actual, work = convolution(
        values, prepared, bias, format=format, padding=padding, tile_batch=3
    )
    height, width = (
        values.shape[-2] + 2 * padding - 2,
        values.shape[-1] + 2 * padding - 2,
    )
    padded = functional.pad(
        values, (padding, padding + (-width) % 4, padding, padding + (-height) % 4)
    )
    coordinates = [
        (batch, y, x)
        for batch in range(2)
        for y in range(0, height, 4)
        for x in range(0, width, 4)
    ]
    patches = torch.stack(
        [padded[batch, :, y : y + 6, x : x + 6] for batch, y, x in coordinates]
    )
    pieces, _ = evaluate(patches, weight, form, format=format)
    expected = torch.empty(2, 129, ((height + 3) // 4) * 4, ((width + 3) // 4) * 4)
    for (batch, y, x), piece in zip(coordinates, pieces):
        expected[batch, :, y : y + 4, x : x + 4] = piece + bias[:, None, None]
    torch.testing.assert_close(
        actual, expected[:, :, :height, :width], rtol=3e-5, atol=3e-5
    )
    assert work["integer_partial_vectors"] == 46 * len(coordinates) * 2 * 2
    assert work["activation_groups"] == 46 * len(coordinates) * 2
    assert work["activation_scale_logical_bits"] == 46 * len(coordinates) * 2 * (
        16 if format == "pot" else 32
    )
    assert work["real_products"] == 46
    assert work["tile_batches"] == (len(coordinates) + 2) // 3


def test_preparation_requires_declared_matching_forms():
    with pytest.raises(ValueError):
        prepare(torch.ones(2, 3, 3, 3), format="linear")
