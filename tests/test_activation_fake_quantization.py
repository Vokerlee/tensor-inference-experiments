"""Quantizer arithmetic, tail groups, layout and reversible diagnostic hooks."""

import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from activation_fake_quantization import ActivationMode, activation_modes, quantize_groups


def test_ties_and_partial_group():
    # First group has scale1; ties use nearest-even. The tail has its own max.
    source = torch.tensor([[7.0, 0.5, 1.5, -2.5, 0.25]])
    original = source.clone()
    output, stats = quantize_groups(source, 4, 4)
    assert torch.equal(output, torch.tensor([[7.0, 0.0, 2.0, -2.0, 0.25]]))
    assert torch.equal(source, original)
    assert stats["groups"] == 2 and stats["group_padding"] == 3


def test_channel_axis_and_zero_groups():
    source = torch.zeros(1, 5, 2, 3, dtype=torch.bfloat16)
    source[:, 4] = 2
    output, stats = quantize_groups(source, 8, 4, axis=1)
    assert torch.equal(output, source) and output.stride() == source.stride()
    assert stats["groups"] == 12 and stats["zero_groups"] == 6


def test_dense_transpose_preserves_strides():
    source = torch.arange(24, dtype=torch.float32).reshape(4, 6).t()
    output, _ = quantize_groups(source, 8, 4)
    assert output.stride() == source.stride()


def test_hook_mode_selection_and_exception_restoration():
    layer = nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1)
    source = torch.tensor([[7.0, 0.5, 1.5, -2.5]])
    baseline = layer(source)
    mode = ActivationMode(group_size=4)
    with pytest.raises(RuntimeError, match="test restoration"):
        with activation_modes(layer, mode) as selected:
            assert selected == [""] and torch.equal(layer(source), baseline)
            mode.bits, mode.label = 4, "low"
            assert torch.equal(layer(source), torch.tensor([[7.0]]))
            assert mode.records[0]["label"] == "low"
            raise RuntimeError("test restoration")
    assert torch.equal(layer(source), baseline) and not layer._forward_pre_hooks


@pytest.mark.parametrize("value,bits,axis", [
    (torch.tensor([float("nan")]), 8, -1),
    (torch.ones(2), 3, -1),
    (torch.ones(2), 8, 1),
    (torch.ones(2, dtype=torch.float64), 8, -1),
    (torch.tensor([torch.finfo(torch.float32).smallest_normal * 2**-23]), 8, -1),
])
def test_invalid_domains(value, bits, axis):
    with pytest.raises(ValueError):
        quantize_groups(value, bits, axis=axis)
