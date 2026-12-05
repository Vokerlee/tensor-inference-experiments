"""Scale semantics, ties, finite extremes, gradual underflow and POT identity."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_spatial_affine_winograd import quantize
from regional_int8_quantization import encode_rows
from audit_spatial_digit_quality import encode_current


def test_pot_preserves_old_codes_and_headers_exactly():
    values = np.random.default_rng(413).normal(size=(3, 37, 6, 6)).astype(np.float32)
    old, headers = quantize(values, (1, 2, 3), 8)
    actual = encode_rows(values, "pot")
    np.testing.assert_array_equal(actual.codes, old)
    np.testing.assert_array_equal(actual.exponents, headers)
    assert actual.steps.dtype == np.float32


def test_linear_uses_current_max_and_nearest_even_without_clipping():
    values = np.array([[127, 128], [127, 0.5], [127, -0.5], [0, 0]], np.float32)
    result = encode_rows(values, "linear")
    np.testing.assert_array_equal(
        result.codes, [[126, 127], [127, 0], [127, 0], [0, 0]]
    )
    assert result.exponents is None and result.steps[-1] == 1
    assert result.steps[0] == np.float32(128) / np.float32(127)


def test_smallest_nonzero_fp32_scale_is_retained_and_clamp_is_recorded():
    value = np.nextafter(np.float32(0), np.float32(1))
    result = encode_rows(np.array([[value, -value]], np.float32), "linear")
    assert result.minimum_step_clamped_groups == 1 and result.steps[0] == value
    np.testing.assert_array_equal(result.codes, [[1, -1]])


def test_largest_finite_fp32_rows_keep_finite_scale_and_codes():
    value = np.finfo(np.float32).max
    result = encode_rows(np.array([[value, -value]], np.float32), "linear")
    assert np.isfinite(result.steps).all()
    np.testing.assert_array_equal(result.codes, [[127, -127]])


@pytest.mark.parametrize(
    "bad",
    [
        np.array([[np.inf]], np.float32),
        np.zeros((2, 0), np.float32),
        np.ones((2, 2), np.float64),
    ],
)
def test_unsupported_rows_are_rejected(bad):
    with pytest.raises(ValueError):
        encode_rows(bad, "linear")


def test_independent_linear_replay_agrees_at_zero_subnormal_tie_and_maximum():
    tiny = np.nextafter(np.float32(0), np.float32(1))
    large = np.finfo(np.float32).max
    values = np.array(
        [[0, 0], [tiny, -tiny], [127, 0.5], [128, 127], [large, -large]], np.float32
    )
    produced = encode_rows(values, "linear")
    codes, steps, exponent, clamped = encode_current(values, "linear")
    np.testing.assert_array_equal(produced.codes, codes)
    np.testing.assert_array_equal(produced.steps, steps)
    assert exponent is None and clamped == produced.minimum_step_clamped_groups == 1
