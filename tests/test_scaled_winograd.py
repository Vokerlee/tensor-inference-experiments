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
    right = (prepared.weights.codes.float()
             * prepared.weights.scales[:, 0, None, :])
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
