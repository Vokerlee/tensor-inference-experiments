"""Mixed source decisions must match each selected fixed-format reconstruction."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from adaptive_source_quantization import quantize_source
from shared_source_quantization import quantize_source as fixed


def test_both_formats_are_selected_and_decode_to_their_fixed_candidates():
    torch.manual_seed(2207)
    source = torch.cat((torch.ones(1, 32, 1, 1), torch.randn(1, 32, 1, 1)), 1).bfloat16()
    actual, stats, arrays = quantize_source(source, threshold_shift=5, return_arrays=True)
    low, _ = fixed(source, bits=4)
    high, _ = fixed(source, bits=8)
    selected = arrays["int4"].repeat_interleave(32, -1).permute(0, 3, 1, 2)
    assert stats["int4_groups"] == stats["int8_groups"] == 1
    torch.testing.assert_close(actual, torch.where(selected, low, high), rtol=0, atol=0)
    assert stats["logical_packed_code_bytes"] == 48
    assert stats["mode_bitmap_bytes"] == 1
    assert stats["conditional_int8_reencode_values"] == 32


def test_zero_tail_and_global_threshold_monotonicity():
    source = torch.zeros(1, 37, 2, 3)
    result, stats = quantize_source(source)
    assert torch.equal(result, source)
    assert stats["int4_groups"] == 12
    assert stats["padded_values"] == 384
    assert stats["mode_bitmap_bytes"] == 2
    torch.manual_seed(730)
    source = torch.randn(1, 64, 3, 5).bfloat16()
    masks = [quantize_source(source, threshold_shift=p, return_arrays=True)[2]["int4"]
             for p in (3, 4, 5)]
    assert not (masks[1] & ~masks[0]).any()
    assert not (masks[2] & ~masks[1]).any()


def test_replication_after_shared_quantization_preserves_equal_copies():
    source = torch.arange(64 * 3 * 5).reshape(1, 64, 3, 5).bfloat16()
    result, _ = quantize_source(source)
    expanded = result.repeat_interleave(2, -2).repeat_interleave(2, -1)
    assert torch.equal(expanded[..., ::2, ::2], expanded[..., 1::2, 1::2])


def test_invalid_and_overflowing_gate_statistics_are_rejected():
    with pytest.raises(ValueError, match="shift"):
        quantize_source(torch.ones(1, 32, 1, 1), threshold_shift=0)
    with pytest.raises(ValueError, match="finite"):
        quantize_source(torch.full((1, 32, 1, 1), torch.finfo(torch.bfloat16).max))
