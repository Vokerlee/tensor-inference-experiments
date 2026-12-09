"""Independent polynomial exactness, counterexample and domain controls."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fidelity_observation_analysis import field_gate, weights


def test_nonuniform_quadratic_and_constant_bias():
    times = np.array([1.0, 0.73, 0.5, 0.28])
    high = [np.full((1, 2, 2, 2), 1 + t + t**2) for t in times]
    low = [value + 0.125 for value in high]
    result = field_gate(high, low, times)
    assert all(row["dense"]["rmse"] < 1e-12 for row in result["candidates"])
    assert result["steps"][-1]["raw"]["rmse"] == 0.125


def test_correction_can_corrupt_an_exact_current_value():
    high = [np.ones((1, 2, 2, 2)) for _ in range(4)]
    low = [high[0] + 1, *high[1:]]
    result = field_gate(high, low, np.arange(4, dtype=np.float64))
    row = next(r for r in result["candidates"] if r["anchor"] == 2)
    assert row["raw"]["rmse"] == 0 and row["dense"]["rmse"] == pytest.approx(1 / 3)


def test_duplicate_timepoints_are_rejected():
    with pytest.raises(ValueError):
        weights([0, 0, 1], 0.5)


def test_withheld_current_reference_does_not_choose_anchor():
    times = np.array([1.0, 0.73, 0.5, 0.28])
    high = [np.full((1, 2, 2, 2), 1 + t) for t in times]
    low = [value + 0.125 for value in high]
    before = field_gate(high, low, times)
    high[-1] = high[-1] * 100
    after = field_gate(high, low, times)
    assert before["geometry_selected_anchor"] == after["geometry_selected_anchor"]
    assert before["steps"][-1]["raw"] != after["steps"][-1]["raw"]


def test_channel_mean_projection_preserves_orthogonal_residual():
    high = [np.ones((1, 2, 2, 2)) for _ in range(4)]
    pattern = np.array([1, -1, -1, 1]).reshape(1, 1, 2, 2)
    low = [value + pattern for value in high]
    result = field_gate(high, low, np.arange(4))
    assert result["steps"][-1]["channel_mean_oracle_fraction"] == 0
    assert all(row["channel_mean"]["ratio_to_raw"] == 1 for row in result["candidates"])


def test_short_trace_still_validates_time_and_shape():
    field = np.zeros((1, 2, 2, 2))
    assert "horizon" in field_gate([field], [field], [0])
    with pytest.raises(ValueError):
        field_gate([field], [field], [float("nan")])
    with pytest.raises(ValueError):
        field_gate([field], [field[:, :1]], [0])
