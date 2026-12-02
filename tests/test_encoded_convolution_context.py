"""Real inner arguments, lazy reuse and exact restoration of module methods."""

from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from encoded_convolution_context import eligible, modified
from encoded_convolution3d import convolution, prepare


class Parent(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv3d(3, 5, 3, padding=(0, 1, 1))
        self.extra = torch.nn.Conv3d(5, 5, 1)
        self.requires_grad_(False)

    def forward(self, values):
        return self.extra(self.conv(functional.pad(values, (0, 0, 0, 0, 1, 1))))


def test_parent_context_is_preserved_and_weights_prepared_once():
    torch.manual_seed(7769)
    model = Parent().eval()
    values = torch.randn(1, 3, 3, 5, 5)
    record = dict(calls=[])
    assert set(eligible(model)) == {"conv"}
    expected, _ = convolution(
        functional.pad(values, (0, 0, 0, 0, 1, 1)),
        prepare(model.conv.weight),
        model.conv.bias,
        padding=model.conv.padding,
        tile_batch=2,
    )
    expected = model.extra(expected)
    assert "forward" not in model.conv.__dict__
    with modified(model, record, tile_batch=2):
        actual = model(values)
        second = model(values)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(second, expected, rtol=0, atol=0)
    assert len(record["weight_preparation"]) == 1 and len(record["calls"]) == 2
    assert record["calls"][0]["input_shape"][2] == 5
    assert record["calls"][0]["output_shape"] == [1, 5, 3, 5, 5]
    assert "forward" not in model.conv.__dict__


def test_failure_restores_an_existing_instance_override_and_rejects_bad_policy():
    model = Parent().eval()
    original = model.conv.forward
    model.conv.forward = original
    with pytest.raises(RuntimeError, match="test failure"):
        with modified(model, dict(calls=[])):
            raise RuntimeError("test failure")
    assert model.conv.__dict__["forward"] is original
    with pytest.raises(ValueError):
        with modified(model, dict(calls=[]), schemes={}):
            pass
    assert model.conv.__dict__["forward"] is original


def test_model_created_in_inference_mode_has_no_update_counter():
    with torch.inference_mode():
        model = Parent().eval()
        assert torch.is_inference(model.conv.weight)
        record = dict(calls=[])
        with modified(model, record, tile_batch=2):
            value = model(torch.ones(1, 3, 1, 4, 4))
        assert value.shape == (1, 5, 1, 4, 4)
        assert len(record["calls"]) == 1
