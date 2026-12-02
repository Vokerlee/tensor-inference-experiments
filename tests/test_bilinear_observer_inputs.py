"""Observer inputs retain K256 scales while differing in physical plane count."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bilinear_observer_inputs import prepare_inputs


@pytest.mark.parametrize("family,planes,subtiles", [("f2", 16, 4), ("sfc46", 46, 1)])
def test_common_region_and_channel_tail_contract(family, planes, subtiles):
    state = prepare_inputs(torch.ones(2, 257, 6, 6), torch.ones(3, 257, 3, 3), family)
    assert state.source.shape == (planes, 2 * subtiles, 257)
    assert state.codes.shape == (planes, 2 * subtiles, 2, 256)
    assert state.quantized_weights.shape == (planes, 257, 3)
    assert torch.count_nonzero(state.codes[:, :, -1, 1:]) == 0
    source, residual = state.residual(torch.float64)
    assert torch.isfinite(residual).all()
    assert state.region_estimates(
        torch.ones(*source.shape[:2], dtype=torch.float64)
    ).shape == (2,)


def test_zero_source_and_coefficients_do_not_create_error_or_invalid_scale():
    state = prepare_inputs(torch.zeros(1, 32, 6, 6), torch.zeros(3, 32, 3, 3), "sfc46")
    _, residual = state.residual(torch.float32)
    assert torch.count_nonzero(residual) == 0
    assert torch.count_nonzero(state.quantized_weights) == 0
    assert (state.scales == 1).all()


def test_unknown_filter_cannot_silently_change_observation_geometry():
    with pytest.raises(ValueError):
        prepare_inputs(torch.ones(1, 3, 6, 6), torch.ones(2, 3, 3, 3), "unknown")
