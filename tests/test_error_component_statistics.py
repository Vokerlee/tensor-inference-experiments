from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from error_component_statistics import components


def array(value):
    return np.array([[[[value]]]], np.float64)


def test_smaller_activation_error_can_lose_persistent_error_compensation():
    before = components(array(0), array(1), array(-0.8), array(0.2))
    after = components(array(0), array(1), array(-0.2), array(0.8))
    assert after["activation_squared"][0] < before["activation_squared"][0]
    assert after["observed_error_squared"][0] > before["observed_error_squared"][0]
    np.testing.assert_allclose(before["persistent_activation_cross"], [-1.6])
    np.testing.assert_allclose(after["persistent_activation_cross"], [-0.4])


def test_rounding_residual_is_separated_from_ideal_activation_error():
    s = components(array(2), array(3), array(4), array(8))
    expected = dict(
        persistent_squared=1,
        activation_squared=16,
        rounding_squared=1,
        persistent_activation_cross=8,
        persistent_rounding_cross=2,
        activation_rounding_cross=8,
        ideal_error_squared=25,
        observed_error_squared=36,
        reference_squared=4,
        closure_maximum_absolute=0,
    )
    for key, value in expected.items():
        np.testing.assert_array_equal(s[key], [value])


def test_regions_are_independent_and_zero_persistent_error_has_no_cross_term():
    ref = np.zeros((2, 1, 1, 1), np.float64)
    activation = np.array([1, -2], np.float64).reshape(ref.shape)
    s = components(ref, ref, activation, activation)
    np.testing.assert_array_equal(s["observed_error_squared"], [1, 4])
    assert not s["persistent_activation_cross"].any()


def test_nonfinite_or_mismatched_signals_are_rejected():
    with pytest.raises(ValueError):
        components(array(0), array(1), array(float("nan")), array(2))
    with pytest.raises(ValueError):
        components(array(0), array(1), np.ones((2, 1, 1, 1)), array(2))
