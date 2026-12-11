"""Hand-derived anchors for the saved-data diagnostic, without model inference."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from saved_headroom_metrics import (
    moment_metrics, radius_squared, spectral_intervals, within_budgets,
)


def fields(mean, *, fourth, maximum, bias=0):
    """Supply declared moment summaries; quantizer-law validation is separate."""
    values = np.asarray(mean, dtype=np.float64).reshape(1, 1, -1)
    return {
        "exact_mean": values.copy(), "group_mean": values.copy(),
        "bias_output_squared": np.array([[bias]], dtype=np.float64),
        "group_maximum": np.full_like(values, maximum),
        "fourth_upper": np.asarray(fourth, dtype=np.float64).reshape(values.shape),
        "bias_cap": np.zeros_like(values), "measured_bias": np.zeros_like(values),
    }


def test_conditional_mse_and_triangle_floor_are_different_contracts():
    # M=4 and squared output bias=9 give expected energy13, but the
    # triangle-family radius has square(2+3)^2=25 even at zero variance.
    result = moment_metrics(fields([4], fourth=[64], maximum=0.25, bias=9),
                            16, np.array([1]))
    assert result["conditional_mse"].item() == 13
    assert result["triangle_floor_squared"].item() == 25


def test_orthogonal_midpoint_rounding_credit_anchor():
    # I128 and128 independent +/-1/2 errors have constant energy32.
    # The old positive-fourth envelope is48; the declared credit ceiling48
    # makes the optimistic floor0. This witness attains the true credit.
    result = moment_metrics(fields([32], fourth=[32], maximum=0.25),
                            1, np.array([128]))
    assert result["old_variance"].item() == 48
    assert result["trace_variance"].item() == 48
    assert result["credit_ceiling"].item() == 48
    assert result["credit_optimistic_variance_floor"].item() == 0
    new = radius_squared(result["coarse_mean"], result["credit_optimistic_variance_floor"],
                         result["output_bias_squared"], 0.01)
    old = radius_squared(result["coarse_mean"], result["old_variance"],
                         result["output_bias_squared"], 0.01)
    assert new.item() == pytest.approx(32)
    assert new.item() <= 36 < old.item()


def test_valid_tail_uses_64_coordinates_instead_of_256():
    result = moment_metrics(fields([1, 1], fourth=[1, 1], maximum=0.25),
                            3, np.array([256, 64]))
    # 6*(1/256+1/64)=15/128. Padding the tail to256 would give3/64.
    assert result["credit_ceiling"].item() == 15 / 128
    assert result["credit_ceiling"].item() != 3 / 64


def test_cohort_triangle_floor_is_not_sum_of_row_triangle_floors():
    mean = np.array([4.0, 0.0])
    bias = np.array([0.0, 9.0])
    per_row = radius_squared(mean, np.zeros(2), bias, 0.5)
    whole = radius_squared(mean.sum(), np.float64(0), bias.sum(), 0.5)
    assert per_row.sum() == 13
    assert whole == 25


def test_zero_reference_and_exact_budget_boundary_are_retained():
    zero = within_budgets(np.array([[0.0, 1.0]]), np.zeros(2), [0.05])
    np.testing.assert_array_equal(zero, [[[True, False]]])
    boundary = within_budgets(np.array([[1.0, np.nextafter(1.0, np.inf)]]),
                              np.ones(2), [1.0])
    np.testing.assert_array_equal(boundary, [[[True, False]]])


def test_spectral_sandwich_against_known_actual_query_guards():
    # Q=diag(9,4,1,0), e=(1,2,0,1), E=6,D=25.
    # Direct top-query guards are54,29,26,25 for ranks0..3.
    result = spectral_intervals(np.diag([9.0, 4.0, 1.0]), 4,
                                np.array([[6.0]]), np.array([[25.0]]))
    low, high = result["lower"][:, 0, 0], result["upper"][:, 0, 0]
    np.testing.assert_array_equal(low, [54, 25, 25, 25])
    np.testing.assert_allclose(high, [54, 341 / 9, 254 / 9, 25], rtol=1e-14)
    actual = np.array([54, 29, 26, 25])
    assert np.all(low <= actual) and np.all(actual <= high)


def test_zero_gram_requires_zero_output_error():
    result = spectral_intervals(np.zeros((2, 2)), 3, np.ones((1, 1)), np.zeros((1, 1)))
    assert not result["lower"].any() and not result["upper"].any()
    with pytest.raises(ValueError, match="Zero Gram"):
        spectral_intervals(np.zeros((2, 2)), 3, np.ones((1, 1)), np.ones((1, 1)))


def test_tiny_negative_spectrum_is_recorded_not_advertised_as_certified():
    result = spectral_intervals(np.diag([2.0, -1e-14]), 3,
                                np.ones((1, 1)), np.ones((1, 1)))
    assert result["eigenvalues_raw"][-1] < 0
    assert result["eigenvalues_used"][-1] == 0
    assert result["diagnostics"]["negative_eigenvalues"] == 1
    assert result["diagnostics"]["diagnostic_negative_flooring"] is True
    assert result["diagnostics"]["numerical_not_certified"] is True


def test_materially_negative_spectrum_rejects():
    with pytest.raises(ValueError, match="materially negative"):
        spectral_intervals(np.diag([2.0, -1.0]), 3, np.ones((1, 1)), np.ones((1, 1)))


@pytest.mark.parametrize("risk", [0, 1, -0.5])
def test_invalid_risk_rejects(risk):
    with pytest.raises(ValueError, match="Risk"):
        radius_squared(np.ones(1), np.ones(1), np.zeros(1), risk)
