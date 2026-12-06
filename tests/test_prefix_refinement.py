from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from opportunistic_precision import select_refinement
from prefix_refinement import LANES, degree_budget, encode
from winograd_precision_control import encode as grid


@pytest.mark.parametrize("lanes", LANES)
@pytest.mark.parametrize("threshold", (1, 2, 4, 8))
def test_chunked_encoder_matches_full_source_selector_exactly(lanes, threshold):
    rng = np.random.default_rng(128)
    x = rng.standard_normal((2, 3, 253), dtype=np.float32)
    x[0, 0] = 0
    x[1, 2, :] = 0
    x[1, 2, 0] = 100
    coarse, fine = grid(x, 8), grid(x, 9)
    old = select_refinement(coarse, fine, threshold=threshold)
    actual = encode(x, coarse.steps, fine.steps, threshold=threshold, lanes=lanes)
    np.testing.assert_array_equal(actual.codes, old.codes)
    np.testing.assert_array_equal(actual.steps, old.steps)
    np.testing.assert_array_equal(actual.refined, old.precision == 9)
    assert (
        actual.statistics["total_encoder_values"]
        <= actual.statistics["full_trial_lazy_encoder_values"]
    )


def test_first_excess_overflow_stops_at_the_actual_lane_boundary():
    x = np.zeros((1, 2, 256), np.float32)
    x[0, 0, :9] = 255
    x[0, 1, :8] = 255
    x[0, 1, 128] = 255
    coarse, fine = grid(x, 8), grid(x, 9)
    actual = encode(x, coarse.steps, fine.steps, threshold=8, lanes=128)
    np.testing.assert_array_equal(actual.fine_visits, [[128, 256]])
    assert actual.statistics["avoided_fine_encoder_values"] == 128
    assert actual.statistics["coarse_encoder_values"] == 512
    np.testing.assert_array_equal(actual.codes, coarse.codes)


def test_zero_budget_bypasses_the_trial_and_zero_rows_skip_encoding():
    x = np.array([[[0] * 16, [1] * 16]], np.float32)
    coarse, fine = grid(x, 8), grid(x, 9)
    result = encode(x, coarse.steps, fine.steps, threshold=0, lanes=128)
    assert result.statistics["fine_encoder_values"] == 0
    assert result.statistics["coarse_encoder_values"] == 16
    np.testing.assert_array_equal(result.codes, coarse.codes)


def test_budget_uses_logical_k_and_full_n_not_panel_width():
    assert degree_budget(256, 128, 16) == 32
    assert degree_budget(256, 4096, 16) == 1
    assert degree_budget(32, 4096, 16) == 0
    assert degree_budget(256, 128, 256) == 256
