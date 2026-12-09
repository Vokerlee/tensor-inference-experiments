"""Input/RNG isolation and selected-observation capture without a model load."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from activation_fake_quantization import ActivationMode, activation_modes
from matched_fidelity_probe import MatchedFidelityProbe


def test_identical_inputs_and_high_return():
    layer = nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1)
    value = torch.tensor([[7.0, 0.5, 1.5, -2.5]])
    baseline = layer(value)
    mode = ActivationMode(group_size=4)
    # A Module callable executes its own hooks; its bound .forward bypasses them.
    probe = MatchedFidelityProbe(layer, mode, bits=(4,))
    with activation_modes(layer, mode):
        result = probe(value)
    assert torch.equal(result, baseline) and mode.bits is None
    assert np.array_equal(probe.arrays["step00-high"], baseline.detach().numpy())
    assert probe.arrays["step00-a4"][0, 0] == 7
    assert np.array_equal(probe.arrays["step00-input-arg0"], value.numpy())


def test_input_copy_isolation():
    mode = ActivationMode()

    def mutating(value):
        value.add_(1)
        return value

    source = torch.tensor([1.0])
    probe = MatchedFidelityProbe(mutating, mode, bits=(4,))
    result = probe(source)
    assert source.item() == 1 and result.item() == 2
    assert np.array_equal(probe.arrays["step00-high"], probe.arrays["step00-a4"])


def test_float64_input_identity_is_not_narrowed():
    value = torch.tensor([1 + 2**-40], dtype=torch.float64)
    probe = MatchedFidelityProbe(lambda x: x, ActivationMode(), bits=())
    probe(value)
    captured = probe.arrays["step00-input-arg0"]
    assert captured.dtype == np.float64 and captured[0] == 1 + 2**-40


def test_mutable_literal_arguments_are_isolated():
    options = {"offset": [1]}

    def forward(value, options):
        options["offset"][0] += 1
        return value + options["offset"][0]

    probe = MatchedFidelityProbe(forward, ActivationMode(), bits=(4,))
    probe(torch.ones(1), options=options)
    assert options == {"offset": [1]}
    assert np.array_equal(probe.arrays["step00-high"], probe.arrays["step00-a4"])


def test_random_evaluations_are_rejected_and_mode_restored():
    mode = ActivationMode()

    def random_forward(value):
        return value + torch.rand_like(value)

    probe = MatchedFidelityProbe(random_forward, mode)
    state = torch.get_rng_state()
    try:
        with pytest.raises(ValueError, match="consumed RNG"):
            probe(torch.ones(2))
        assert mode.bits is None
    finally:
        torch.set_rng_state(state)
