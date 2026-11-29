"""Model adapters must propagate outputs and restore forwards after failures."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from producer_grid_models import Configuration, modified


def test_adapter_changes_model_outputs_and_restores_forward_after_exception():
    torch.manual_seed(353)
    layer = torch.nn.Conv2d(5, 3, 3, padding=1).eval()
    values = torch.randn(1, 5, 5, 7)
    original = layer(values)
    forward = layer.forward
    records = []
    with pytest.raises(RuntimeError, match="deliberate"):
        with modified({"convolution": layer}, Configuration(source_bits=4), records, tile_batch=3):
            changed = layer(values)
            assert changed.shape == original.shape
            assert not torch.equal(changed, original)
            assert records[0]["source_original_values"] == values.numel()
            raise RuntimeError("deliberate")
    assert layer.forward == forward
    torch.testing.assert_close(layer(values), original, rtol=0, atol=0)


def test_adapter_rejects_depthwise_without_mutating_forward():
    layer = torch.nn.Conv2d(5, 5, 3, groups=5)
    forward = layer.forward
    with pytest.raises(ValueError):
        with modified({"depthwise": layer}, Configuration(), []):
            pytest.fail("unsupported layer was accepted")
    assert layer.forward == forward
