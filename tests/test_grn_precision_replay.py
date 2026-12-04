"""Independent arithmetic replay through a complete two-MLP changed graph."""

from pathlib import Path
import sys

import numpy as np
import pytest
from timm.layers.mlp import GlobalResponseNormMlp
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_grn_gain_placement import prepare as independent_prepare
from grn_precision_replay import changed
from grn_precision_torch import CASES, changed_mlps, prepare


@pytest.mark.parametrize("case", [c for c in CASES if c != "native"])
def test_independent_current_trajectory_matches_all_operator_outputs_and_traces(case):
    torch.manual_seed(20261205)
    torch.set_num_threads(2)
    model = (
        torch.nn.Sequential(GlobalResponseNormMlp(8, 32), GlobalResponseNormMlp(8, 32))
        .eval()
        .requires_grad_(False)
    )
    for layer in model:
        layer.grn.weight.uniform_(-0.9, 0.9)
        layer.grn.bias.uniform_(-0.5, 0.5)
    mlps = dict(model.named_children())
    x = torch.randn(1, 5, 6, 8)
    producer, _ = prepare(mlps)
    independent = {}
    for name, layer in mlps.items():
        q, s, w = independent_prepare(layer.fc2.weight.numpy())
        offset = functional.linear(
            layer.grn.bias, torch.from_numpy(w), layer.fc2.bias
        ).numpy()
        independent[name] = q, s, w, offset
    calls, arrays = [], {}
    with torch.inference_mode():
        native_before = model(x)
        with changed_mlps(mlps, producer, case, calls, arrays):
            expected = model(x)
        seen = []

        def verify(name, actual, trace):
            row = calls[len(seen)]
            assert row["layer"] == name + ".grn"
            for key, value in actual.items():
                assert row[key] == value, key
            for key, value in trace.items():
                np.testing.assert_array_equal(
                    arrays[row["trace_prefix"] + "-" + key].view(np.uint8),
                    value.view(np.uint8),
                )
            seen.append(name)

        with changed(mlps, independent, case, verify):
            actual = model(x)
        native_after = model(x)
    assert seen == list(mlps)
    assert expected.numpy().tobytes() == actual.numpy().tobytes()
    assert native_before.numpy().tobytes() == native_after.numpy().tobytes()


def test_shape_hybrid_can_select_different_operators_in_one_actual_graph():
    torch.manual_seed(261205)
    model = (
        torch.nn.Sequential(
            GlobalResponseNormMlp(8, 32, 8), GlobalResponseNormMlp(8, 32, 16)
        )
        .eval()
        .requires_grad_(False)
    )
    for layer in model:
        layer.grn.weight.uniform_(-0.9, 0.9)
        layer.grn.bias.uniform_(-0.5, 0.5)
    x = torch.randn(1, 5, 8, 8)
    mlps = dict(model.named_children())
    bank, _ = prepare(mlps)
    independent = {}
    for name, layer in mlps.items():
        q, s, w = independent_prepare(layer.fc2.weight.numpy())
        offset = functional.linear(
            layer.grn.bias, torch.from_numpy(w), layer.fc2.bias
        ).numpy()
        independent[name] = q, s, w, offset
    calls, arrays, seen = [], {}, []
    with torch.inference_mode():
        with changed_mlps(mlps, bank, "shape-hybrid4", calls, arrays):
            expected = model(x)

        def verify(name, actual, trace):
            row = calls[len(seen)]
            assert row["effective_case"] == actual["effective_case"]
            assert row["output_identity"] == actual["output_identity"]
            seen.append(name)

        with changed(mlps, independent, "shape-hybrid4", verify):
            actual = model(x)
    assert [row["effective_case"] for row in calls] == ["early8-w", "bf16-post8"]
    assert expected.numpy().tobytes() == actual.numpy().tobytes()
    assert seen == list(mlps)
