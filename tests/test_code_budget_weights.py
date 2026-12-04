"""Quantized-weight geometry and exact original-parameter restoration."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from code_budget_weights import encode_weight, fixed_weights


def test_weight_codes_include_channel_specific_scales_and_padding():
    values = torch.zeros(3, 257)
    values[0, 0], values[1, 0], values[2, 256] = 127, 254, -127
    codes, steps, restored = encode_weight(values)
    assert codes.shape == (3, 2, 256) and codes.dtype == np.int8
    assert steps[0, 0] == 1 and steps[1, 0] == 2
    assert codes[2, 1, 0] == -127 and not codes[:, 1, 1:].any()
    assert torch.equal(restored, values)


def test_fixed_weights_restore_parameter_identity_after_exception():
    layer = torch.nn.Linear(32, 4)
    original = layer.weight
    bank = {"layer": encode_weight(original)[2]}
    with pytest.raises(RuntimeError):
        with fixed_weights({"layer": layer}, bank):
            assert layer.weight is not original
            raise RuntimeError("early inference failure")
    assert layer.weight is original


def test_nonfinite_weight_does_not_silently_make_codes():
    with pytest.raises(ValueError):
        encode_weight(torch.full((2, 2), float("inf")))
