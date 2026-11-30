"""Shared quantization must change both convolution and shortcut readers."""

from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as functional
from diffusers.models.autoencoders.autoencoder_dc import DCUpBlock2d

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from shared_source_quantization import changed_inputs, quantize_source


def test_real_upsample_block_shortcut_and_convolution_receive_same_source():
    torch.manual_seed(797)
    block = DCUpBlock2d(32, 16, interpolate=True, shortcut=True).eval()
    source = torch.randn(1, 32, 3, 5)
    quantized, _ = quantize_source(source, bits=4)
    expected = block(quantized)
    conv_only = block.conv(functional.interpolate(quantized, scale_factor=2, mode="nearest"))
    conv_only += functional.pixel_shuffle(source.repeat_interleave(block.repeats, dim=1), 2)
    records = []
    with changed_inputs({"upsample": block}, records, bits=4):
        actual = block(source)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(actual, conv_only)
    assert records[0]["source_changed_values"] > 0
    assert not block._forward_pre_hooks


def test_hooks_are_removed_after_reader_failure():
    class Failure(torch.nn.Module):
        def forward(self, source):
            raise RuntimeError("reader failure")

    block = Failure()
    with pytest.raises(RuntimeError, match="reader failure"):
        with changed_inputs({"failure": block}, []):
            block(torch.ones(1, 32, 2, 2))
    assert not block._forward_pre_hooks


def test_group_tail_costs_and_exact_zero_groups_are_explicit():
    source = torch.zeros(1, 37, 2, 3)
    result, stats = quantize_source(source)
    torch.testing.assert_close(result, source, rtol=0, atol=0)
    assert stats["padded_values"] == 64 * 2 * 3
    assert stats["zero_groups"] == 12
    assert stats["scale_bytes_assuming_int16"] == 24
    assert stats["logical_packed_code_bytes"] == 384


def test_finite_source_cannot_silently_overflow_reconstructed_output():
    source = torch.full((1, 32, 1, 1), torch.finfo(torch.bfloat16).max, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="reconstructed"):
        quantize_source(source)
