from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from inverse_axis_scale_sharing import group_view, ungroup_view, shared, select


@pytest.mark.parametrize(
    "axis,maxima", [("row", [4, 8, 12, 16]), ("column", [13, 14, 15, 16])]
)
def test_grouping_is_reversible_and_uses_literal_coordinate_maxima(axis, maxima):
    values = np.arange(1, 17, dtype=np.float32).reshape(16, 1, 1)
    np.testing.assert_array_equal(ungroup_view(group_view(values, axis), axis), values)
    result = shared(values, axis)
    step = group_view(result.steps, axis)
    np.testing.assert_array_equal(step, np.broadcast_to(step[:, :, :1], step.shape))
    assert np.all(step[:, 0, 0].astype(np.float64) * 127 >= maxima)
    assert np.all(step[:, 0, 0].astype(np.float64) * 127 < np.array(maxima) + 1e-5)
    reconstruction = result.codes.astype(np.float32) * result.steps[:, :, None]
    assert np.all(
        np.abs(reconstruction - values) <= result.steps[:, :, None] / 2 + 1e-6
    )


def test_tile_sharing_uses_one_current_scale_per_window():
    values = np.arange(1, 97, dtype=np.float32).reshape(16, 2, 3)
    result = shared(values, "tile")
    assert np.all(result.steps == result.steps[:1])
    assert (result.codes.max(axis=(0, 2)) == 127).all()


@pytest.mark.parametrize("axis", ["row", "column"])
def test_equal_ranges_admit_and_half_conditional_scale_work(axis):
    values = np.ones((16, 2, 3), np.float32)
    baseline = shared(values, "coordinate")
    candidate = shared(values, axis)
    result, decision = select(values, baseline, candidate, axis=axis, ratio=1)
    assert decision["shared_groups"] == 8
    assert decision["source_active_early_scale_vectors"] == 32
    assert decision["potential_scale_vectors"] == 16
    np.testing.assert_array_equal(result.codes, baseline.codes)
    np.testing.assert_array_equal(result.steps, baseline.steps)


def test_zero_groups_and_one_active_middle_coordinate_cannot_claim_savings():
    values = np.zeros((16, 1, 2), np.float32)
    values.reshape(4, 4, 1, 2)[1, 1] = 1
    baseline = shared(values, "coordinate")
    candidate = shared(values, "column")
    _, decision = select(values, baseline, candidate, axis="column", ratio=None)
    assert decision["shared_groups"] == 0
    assert decision["potential_scale_vectors"] == 1
    assert decision["source_active_early_scale_vectors"] == 1


def test_ratio_gate_rejects_range_imbalance_without_an_error_oracle():
    values = np.arange(1, 17, dtype=np.float32).reshape(16, 1, 1)
    baseline = shared(values, "coordinate")
    candidate = shared(values, "column")
    _, decision = select(values, baseline, candidate, axis="column", ratio=1)
    assert decision["shared_groups"] == 0
    _, unbounded = select(values, baseline, candidate, axis="column", ratio=None)
    assert unbounded["shared_groups"] == 4
    with pytest.raises(ValueError):
        select(values, baseline, candidate, axis="column", ratio=0.5)
