"""Actual two-layer graph substitution and restoration of a failed encoder."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from timm.layers.mlp import GlobalResponseNormMlp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from grn_precision_torch import changed_mlps, prepare
from grn_producer_source import source


@pytest.mark.parametrize("case", ("early8-a", "early8-w", "shape-hybrid4"))
def test_causal_source_preserves_all_current_graph_outputs_and_records(case):
    torch.manual_seed(5125)
    torch.set_num_threads(2)
    model = torch.nn.Sequential(
        *[GlobalResponseNormMlp(16, hidden_features=384) for _ in range(2)]
    ).eval()
    x = torch.randn(1, 8, 8, 16)
    mlps = dict(model.named_children())
    with torch.inference_mode():
        bank, _ = prepare(mlps)
        old, old_arrays = [], {}
        with changed_mlps(mlps, bank, case, old, old_arrays):
            expected = model(x).numpy()
        new, new_arrays = [], {}
        with changed_mlps(mlps, bank, case, new, new_arrays, source_encoder=source):
            actual = model(x).numpy()
    assert actual.tobytes() == expected.tobytes()
    assert new == old and set(new_arrays) == set(old_arrays)
    for key in new_arrays:
        assert new_arrays[key].dtype == old_arrays[key].dtype
        assert new_arrays[key].tobytes() == old_arrays[key].tobytes()


def test_failed_encoder_does_not_leave_replaced_native_layer_forward():
    layer = GlobalResponseNormMlp(16, hidden_features=384).eval()
    original = layer.forward

    def fail(*args):
        raise RuntimeError("source failure")

    with torch.inference_mode():
        bank, _ = prepare({"layer": layer})
        with pytest.raises(RuntimeError, match="source failure"):
            with changed_mlps(
                {"layer": layer}, bank, "early8-w", [], {}, source_encoder=fail
            ):
                layer(torch.zeros(1, 2, 2, 16))
    assert layer.forward == original
