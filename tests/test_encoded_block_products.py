"""Encoded operands must preserve legacy partial products and padding."""

from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from block_scale_formats import encode, prepare, multiply as legacy
from encoded_block_products import multiply


@pytest.mark.parametrize("channels,outputs", [(17, 7), (256, 128), (257, 129)])
def test_reused_encoding_preserves_all_partial_output_bytes(channels, outputs):
    generator = torch.Generator().manual_seed(62719)
    source = torch.randn(2, 3, channels, generator=generator)
    weight = torch.randn(2, channels, outputs, generator=generator)
    prepared = prepare(weight, "linear", 256)
    padded = functional.pad(source, (0, (-channels) % 256)).reshape(2, 3, -1, 256)
    codes, scales = encode(padded, "linear")
    expected, old_work = legacy(source, prepared, "linear")
    actual, work = multiply(codes, scales, prepared)
    assert torch.equal(actual, expected)
    assert work == old_work


def test_zero_source_and_padded_tail_remain_exact_zero():
    source = torch.zeros(1, 2, 257)
    prepared = prepare(torch.ones(1, 257, 129), "linear", 256)
    codes, scales = encode(
        functional.pad(source, (0, 255)).reshape(1, 2, 2, 256), "linear"
    )
    output, work = multiply(codes, scales, prepared)
    assert torch.count_nonzero(output) == 0
    assert work["integer_partial_vectors"] == 8


def test_invalid_partial_geometry_is_rejected():
    prepared = prepare(torch.ones(1, 17, 7), "linear", 256)
    with pytest.raises(ValueError):
        multiply(
            torch.zeros(1, 2, 1, 128, dtype=torch.int8), torch.ones(1, 2, 1), prepared
        )
