"""Known linear sums, final-store liveness and repeated storage-error effects."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from retained_linear_sum import accumulate
from retained_state_formats import FORMATS


def test_known_temporal_inverse_records_only_live_intermediate_states():
    values = np.arange(4 * 2 * 3 * 128, dtype=np.float32).reshape(4, 2, 3, 128) / 128
    coefficients = np.array([[0.5, 0.5, 0.5, 0], [0, 0.5, -0.5, -0.5]], np.float32)
    result = accumulate(values, coefficients, "fp32")
    expected = np.stack(
        [
            (values[0] + values[1] + values[2]) * 0.5,
            (values[1] - values[2] - values[3]) * 0.5,
        ]
    )
    np.testing.assert_array_equal(result.values, expected)
    assert [(e.term, e.output) for e in result.events] == [
        (0, 0),
        (1, 0),
        (1, 1),
        (2, 1),
    ]
    assert all(not e.squared_error.any() for e in result.events)
    assert result.valid_fp32_write_bytes == 4 * 2 * 3 * 128 * 4
    assert result.scalar_additions == result.scalar_multiplications == 6 * 2 * 3 * 128


def test_repeated_loss_is_not_assumed_to_be_independent_noise():
    values = np.array([[32768, 3], [0, -3]], np.float32)
    result = accumulate(values, np.ones((1, 2), np.float32), "scaled-int16")
    # First store turns3 into4; the subsequent -3 leaves1, not the exact zero.
    np.testing.assert_array_equal(result.values, [[32768, 1]])
    assert result.events[0].squared_error.item() == 1
    assert result.code_write_bytes == 256 and result.header_write_bytes == 2
    assert result.valid_fp32_write_bytes == 8


@pytest.mark.parametrize("format", FORMATS)
def test_zero_outputs_and_single_use_skip_unnecessary_stores(format):
    result = accumulate(
        np.ones((3, 1, 7), np.float32),
        np.array([[0, 0, 0], [0, -2, 0]], np.float32),
        format,
    )
    assert result.events == ()
    np.testing.assert_array_equal(
        result.values, np.array([[[0] * 7], [[-2] * 7]], np.float32)
    )
    assert result.valid_fp32_write_bytes == 0


def test_invalid_shapes_formats_nonfinite_and_update_overflow_are_rejected():
    values = np.ones((2, 3), np.float32)
    for bad_values, bad_coefficients in [
        (values.astype(float), np.ones((1, 2), np.float32)),
        (values, np.ones((1, 3), np.float32)),
        (values, np.ones((1, 2), np.float64)),
        (values * np.nan, np.ones((1, 2), np.float32)),
    ]:
        with pytest.raises(ValueError):
            accumulate(bad_values, bad_coefficients)
    with pytest.raises(ValueError):
        accumulate(values, np.zeros((1, 2), np.float32), "unknown")
    with pytest.raises(ValueError, match="nonfinite FP32 linear update"):
        accumulate(
            np.full((2, 3), np.finfo(np.float32).max, np.float32),
            np.array([[0, 2]], np.float32),
            "fp32",
        )
