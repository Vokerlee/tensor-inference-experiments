"""End-to-end transformed convolution and operand-scale contracts."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scaled_winograd import convolution, prepare


@pytest.mark.parametrize("tile", [2, 4])
@pytest.mark.parametrize("format", ["pot", "dyadic3", "linear"])
def test_complete_convolution_matches_explicitly_reconstructed_operands(tile, format):
    from winograd_reference import inverse_outputs, transforms
    from winograd_streaming import map_tiles
    from block_scale_formats import encode

    generator = torch.Generator().manual_seed(1519)
    source = torch.randn(1, 13, 5, 7, generator=generator)
    weight = torch.randn(7, 13, 3, 3, generator=generator)
    prepared = prepare(weight, format=format, tile=tile)
    result, stats = convolution(source, prepared, format=format, tile_batch=3)
    right = prepared.weights.codes.float() * prepared.weights.scales[:, 0, None, :]
    scheme = transforms(tile, dtype=torch.float32)

    def consume(values):
        groups = torch.nn.functional.pad(values, (0, 243))
        codes, scale = encode(groups, format)
        products = torch.bmm(codes.float(), prepared.weights.codes.float())
        products = products * scale[:, :, None] * prepared.weights.scales[:, 0, None]
        return inverse_outputs(products, scheme)

    expected, _ = map_tiles(source, right.shape[-1], consume, tile=tile, tile_batch=3)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert stats["K"] == 256 and stats["N"] == 128
    rows = ((5 + tile - 1) // tile) * ((7 + tile - 1) // tile)
    assert stats["integer_partial_vectors"] == (tile + 2) ** 2 * rows


def test_rectangular_sfc_controls_stream_complete_spatial_tails():
    from symbolic_fourier import sfc4
    from winograd_reference import (
        input_tiles,
        inverse_outputs,
        restore_tiles,
        transform_inputs,
    )
    from block_scale_formats import multiply

    generator = torch.Generator().manual_seed(60716)
    values = torch.randn(2, 3, 7, 9, generator=generator).bfloat16().float()
    weight = torch.randn(5, 3, 3, 3, generator=generator).bfloat16().float()
    scheme = sfc4().torch(dtype=torch.float32)
    prepared = prepare(weight, format="linear", scheme=scheme)
    actual, stats = convolution(values, prepared, format="linear", tile_batch=3)
    patches, shape = input_tiles(values, 4, 1)
    products, _ = multiply(
        transform_inputs(patches, scheme), prepared.weights, "linear"
    )
    expected = restore_tiles(inverse_outputs(products, scheme), shape, 4)
    assert torch.equal(actual, expected)
    assert actual.shape == (2, 5, 7, 9)
    assert stats["integer_partial_vectors"] == 49 * len(patches)
