from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from inverse_axis_scale_sharing import group_view, ungroup_view, shared
from three_plus_one_scales import isolate
from winograd_precision_control import encode


@pytest.mark.parametrize("axis", ["row", "column"])
@pytest.mark.parametrize("channels", [1, 17, 256])
def test_isolated_grid_matches_independent_three_row_encoding(axis, channels):
    values = (
        np.random.default_rng(channels)
        .normal(size=(16, 3, channels))
        .astype(np.float32)
    )
    for fixed in (None, 0, 1, 2, 3):
        actual, decision = isolate(values, axis=axis, index=fixed)
        source = group_view(values, axis)
        codes, steps = group_view(actual.codes, axis), group_view(actual.steps, axis)
        for g in range(4):
            for m in range(3):
                o = decision["outlier"][g, m]
                other = [i for i in range(4) if i != o]
                expected = encode(source[g, m, other].reshape(1, -1), 8)
                np.testing.assert_array_equal(
                    codes[g, m, other].reshape(1, -1), expected.codes
                )
                assert (steps[g, m, other] == expected.steps.item()).all()
                single = encode(source[g, m, o][None], 8)
                np.testing.assert_array_equal(codes[g, m, o], single.codes[0])


@pytest.mark.parametrize("axis", ["row", "column"])
def test_current_range_guard_selects_full_split_or_independent(axis):
    # One row each: balanced, isolated large range, multiple large ranges.
    grouped = np.broadcast_to(
        np.array([[1, 1, 1, 1], [1, 32, 1, 1], [1, 32, 16, 1]], np.float32)[
            None, :, :, None
        ],
        (4, 3, 4, 1),
    )
    values = ungroup_view(grouped, axis)
    result, decision = isolate(values, axis=axis, ratio=2)
    np.testing.assert_array_equal(decision["mode"], np.tile([1, 2, 0], (4, 1)))
    np.testing.assert_array_equal(decision["outlier"], np.tile([0, 1, 1], (4, 1)))
    base = shared(values, "coordinate")
    np.testing.assert_array_equal(result.codes[:, 2], base.codes[:, 2])
    np.testing.assert_array_equal(result.steps[:, 2], base.steps[:, 2])


def test_zero_rows_do_not_set_live_ranges_or_claim_dynamic_sharing():
    values = np.zeros((16, 2, 7), np.float32)
    values[0, 1] = np.float32(0.001)
    result, decision = isolate(values, axis="row", ratio=2)
    np.testing.assert_array_equal(decision["mode"], 0)
    baseline = shared(values, "coordinate")
    np.testing.assert_array_equal(result.codes, baseline.codes)
    np.testing.assert_array_equal(result.steps, baseline.steps)
    unconditional, _ = isolate(values, axis="row")
    assert np.abs(unconditional.codes).max() <= 127


def test_invalid_index_ratio_axis_and_source_are_rejected():
    values = np.ones((16, 1, 2), np.float32)
    for kwargs in ({"index": 4}, {"index": True}, {"ratio": 0.5}, {"ratio": np.inf}):
        with pytest.raises(ValueError):
            isolate(values, axis="row", **kwargs)
    with pytest.raises(ValueError):
        isolate(values, axis="bad")
    with pytest.raises(ValueError):
        isolate(values.astype(np.float64), axis="row")
