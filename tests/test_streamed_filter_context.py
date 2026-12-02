"""Layer integration keeps the policy while exposing changed inverse rounding."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_filter_context import routed


@torch.inference_mode()
def test_streamed_layer_preserves_policy_and_reports_peak_not_sum(tmp_path):
    torch.manual_seed(7421)
    layer = torch.nn.Conv2d(256, 129, 3, padding=1).eval()
    original = layer.forward
    values = torch.randn(1, 256, 5, 7)
    outputs, records = [], []
    for stream in (False, True):
        record = {"case": "stream" if stream else "materialized", "calls": []}
        with routed(
            {"conv": layer},
            record,
            mode="auto",
            format="ipot8-r12",
            margin=1,
            tile_batch=2,
            output=tmp_path,
            shared_weights=True,
            stream_inverse=stream,
        ):
            outputs.append(layer(values))
        records.append(record)
    assert layer.forward == original
    relative = torch.linalg.vector_norm(
        outputs[1] - outputs[0]
    ) / torch.linalg.vector_norm(outputs[0])
    assert relative < 2e-6
    old, new = (row["calls"][0] for row in records)
    assert old["observer"] == new["observer"]
    assert old["integer_partial_vectors"] == new["integer_partial_vectors"]
    assert (
        old["product_execution"]["selected_row_n128_windows"]
        == new["product_execution"]["selected_row_n128_windows"]
    )
    assert new["inverse_schedule"] == "plane-spatial"
    assert new["maximum_selected_product_bytes"] < old["maximum_selected_product_bytes"]
    with np.load(tmp_path / old["decisions"], allow_pickle=False) as before, np.load(
        tmp_path / new["decisions"], allow_pickle=False
    ) as after:
        assert set(before.files) == set(after.files)
        assert all(np.array_equal(before[key], after[key]) for key in before.files)
        take = after["selected_sfc46"]
    peaks = []
    for first in range(0, len(take), 2):
        mask = take[first : first + 2]
        a, b = 4 * int((~mask).sum()), int(mask.sum())
        peaks.append((16 * len(mask) + 2 * (a + b) + 2 * max(a, b)) * 128 * 4)
    assert new["shared_receiver"]["proposed_int8_result_panel_bound_bytes"] == max(
        peaks
    )


def test_streamed_context_requires_a_shared_plan(tmp_path):
    layer = torch.nn.Conv2d(256, 129, 3, padding=1)
    with pytest.raises(ValueError, match="requires shared"):
        with routed(
            {"conv": layer},
            {"case": "bad", "calls": []},
            mode="auto",
            format="ipot8-r12",
            margin=1,
            tile_batch=2,
            output=tmp_path,
            stream_inverse=True,
        ):
            pass
