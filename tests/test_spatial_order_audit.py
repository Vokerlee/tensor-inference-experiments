"""Independent replay accepts producer traces and rejects distinct corruptions."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_precision_torch import spatial_linear
from spatial_order_audit import verify


def evidence(method):
    rng = np.random.default_rng(42)
    value = torch.from_numpy(rng.normal(size=(1, 4, 4, 256)).astype(np.float32))
    _, call, trace = spatial_linear(
        value, torch.zeros((2, 256)), None, "energy-t4", drop_order=method
    )
    return dict(call, trace_prefix="c"), {
        "c-" + key: value for key, value in trace.items()
    }


@pytest.mark.parametrize("method", ("fixed", "ascending", "leading-bit"))
@torch.inference_mode()
def test_independent_replay_accepts_all_declared_orders(method):
    call, data = evidence(method)
    assert verify(call, data, "energy-t4", 4, method) == 1


@pytest.mark.parametrize("corruption", ("permutation", "mode", "work"))
@torch.inference_mode()
def test_independent_replay_rejects_bad_routing_admission_and_work(corruption):
    call, data = evidence("leading-bit")
    if corruption == "permutation":
        data["c-drop_indices"][0, 0] = data["c-drop_indices"][0, 1]
    elif corruption == "mode":
        index = data["c-drop_indices"][0, 0]
        data["c-widths"][0, index] = 8 if data["c-widths"][0, index] == 0 else 0
    else:
        call["source_order_comparators"] -= 1
    with pytest.raises(AssertionError):
        verify(call, data, "energy-t4", 4, "leading-bit")
