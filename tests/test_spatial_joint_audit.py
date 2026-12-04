"""Independent bracket checks reject distinct trace and work corruptions."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_precision_torch import spatial_linear
from spatial_joint_audit import verify


def evidence():
    rng = np.random.default_rng(42)
    value = torch.from_numpy(rng.normal(size=(1, 8, 8, 384)).astype(np.float32))
    _, call, trace = spatial_linear(
        value, torch.zeros((2, 384)), None, "energy-t4", energy_allocator="joint"
    )
    return dict(call, trace_prefix="c"), {"c-" + k: v.copy() for k, v in trace.items()}


@torch.inference_mode()
def test_independent_joint_trace_replays_actual_source_modes():
    call, data = evidence()
    assert verify(call, data, "energy-t4", 4) == 4


@pytest.mark.parametrize("bad", ("width", "price", "work", "valid", "boundary"))
@torch.inference_mode()
def test_joint_audit_rejects_bad_modes_brackets_inventory_and_validity(bad):
    call, data = evidence()
    if bad == "width":
        data["c-widths"][0, 0] = 4
    elif bad == "price":
        data["c-joint-high_prices"][0] -= 1
    elif bad == "work":
        call["source_price_evaluations"] += 1
    elif bad == "valid":
        data["c-joint-valid"][0, 0, 0] = True
    else:
        data["c-joint-boundary_accepted"][0, 1] ^= True
    with pytest.raises(AssertionError):
        verify(call, data, "energy-t4", 4)
