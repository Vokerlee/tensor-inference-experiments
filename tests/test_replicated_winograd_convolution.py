"""Plane elision must preserve complete convolution outputs and safe fallback."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from integer_winograd import prepare
from replicated_winograd_convolution import convolution
from winograd_reference import transform_weights, transforms


@pytest.mark.parametrize("block", [128, 256])
def test_full_integer_convolution_elides_support_without_changing_outputs(block):
    generator = torch.Generator().manual_seed(887)
    source = torch.randn(1, 37, 3, 5, generator=generator).bfloat16().float()
    source = source.repeat_interleave(2, -2).repeat_interleave(2, -1)
    weight = torch.randn(7, 37, 3, 3, generator=generator).bfloat16().float()
    weights = prepare(transform_weights(weight, transforms(dtype=torch.float32)), block)
    dense, _ = convolution(source, weights, mode="off", tile_batch=3)
    actual, stats = convolution(source, weights, mode="on", tile_batch=5)
    torch.testing.assert_close(actual, dense, rtol=0, atol=0)
    assert stats["integer_partial_vectors"] * 16 == stats["dense_partial_vectors"] * 9
    assert stats["batches_with_nine_planes"] > 1
    assert stats["full_f2_input_transform_planes"] == 16


def test_nonreplicated_source_auto_falls_back_instead_of_silently_discarding_terms():
    generator = torch.Generator().manual_seed(889)
    source = torch.randn(1, 32, 6, 8, generator=generator)
    weight = torch.randn(3, 32, 3, 3, generator=generator)
    weights = prepare(transform_weights(weight, transforms(dtype=torch.float32)), 256)
    dense, _ = convolution(source, weights, mode="off")
    actual, stats = convolution(source, weights, mode="auto")
    torch.testing.assert_close(actual, dense, rtol=0, atol=0)
    assert stats["batches_with_dense_fallback"] > 0
    assert stats["elided_partial_vectors"] == 0
    with pytest.raises(ValueError, match="support contract"):
        convolution(source, weights, mode="on")
