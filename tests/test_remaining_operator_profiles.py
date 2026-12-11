from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from remaining_operator_profiles import certificates, exact_integer_gram, round_gamma32, weight_profiles


def test_exact_gram_matches_integer_arithmetic_with_mixed_scale_codes():
    a = np.array([[1., -2., 4.], [3., 1., -1.]])
    g, proof = exact_integer_gram(a / 8, [-3])
    np.testing.assert_array_equal(g, a.astype(np.int64) @ a.astype(np.int64).T)
    assert proof['binary64_partial_absolute_bound'] == 48
    assert proof['preprocessing_gram_macs'] == 12


def test_unsupported_exactness_domain_is_rejected():
    with pytest.raises(ValueError):
        exact_integer_gram(np.array([[2. ** 30, 1.]]), [0])
    with pytest.raises(ValueError):
        exact_integer_gram(np.array([[.25]]), [0])


def test_weight_only_greedy_removes_largest_diagonal_panel_first():
    p = weight_profiles(np.diag([9, 1, 4]).astype(np.int64), 0, panel_width=1)
    np.testing.assert_array_equal(p['order'], [[0, 1, 2], [0, 2, 1]])
    np.testing.assert_array_equal(p['gamma_integer'], [[9, 4, 4, 0], [9, 4, 1, 0]])
    assert np.all(p['gamma_exact'] >= p['spectral_oracle'])


def test_fp32_metadata_rounds_up_against_exact_rational():
    value = round_gamma32(2 ** 25 + 1, -25)
    assert Fraction.from_float(float(value)) >= Fraction(2 ** 25 + 1, 2 ** 25)
    assert value > 1.
    assert round_gamma32(0, 0) == 0
    with pytest.raises(ValueError):
        round_gamma32(1, -160)
    with pytest.raises(ValueError):
        round_gamma32(1, 200)


def test_running_minimum_preserves_an_earlier_full_error_bound():
    gamma = np.array([[10., 9., 0.], [10., 9., 0.]])
    p = dict(order=np.array([[0, 1], [0, 1]]), gamma_exact=gamma,
             gamma_fp32_up=gamma.astype(np.float32), spectral_oracle=gamma)
    c = certificates(np.array([[9., .5]]), np.array([100., 100.]), np.array([[1.]]), p)
    np.testing.assert_array_equal(c['raw_error_upper'][0, 0, 0], [10., 18., 9.5])
    np.testing.assert_array_equal(c['running_error_upper'][0, 0, 0], [10., 10., 9.5])


def test_zero_reference_is_not_a_certificate_for_zero_error():
    p = weight_profiles(np.zeros((2, 2), dtype=np.int64), 0, panel_width=1)
    c = certificates(np.zeros((1, 2)), np.zeros(2), np.zeros((1, 1)), p)
    assert not c['accepted_by_prefix'].any()


def test_remaining_metadata_is_monotone_with_negative_off_diagonal_entries():
    g = np.array([[5, -2, 1], [-2, 4, -1], [1, -1, 2]], dtype=np.int64)
    p = weight_profiles(g, -2, panel_width=1)
    assert np.all(np.diff(p['gamma_integer'], axis=1) <= 0)
    assert np.all(p['gamma_fp32_up'] >= p['gamma_exact'])
    assert np.all(p['gamma_integer'][:, -1] == 0)


def test_profile_rejects_noninteger_asymmetric_or_overflowing_inputs():
    with pytest.raises(ValueError):
        weight_profiles(np.eye(2), 0)
    with pytest.raises(ValueError):
        weight_profiles(np.array([[1, 2], [0, 1]], dtype=np.int64), 0)
    with pytest.raises(ValueError):
        weight_profiles(np.diag([2 ** 62, 1]).astype(np.int64), 0)
    with pytest.raises(ValueError):
        weight_profiles(np.diag([2 ** 53 + 1, 1]).astype(np.int64), 0)


def test_first_certificate_rule_does_not_select_a_later_cheaper_oracle():
    from remaining_operator_profiles import first_certificate_controller
    accepted = np.array([[False, False, True, True], [False, False, False, True]])
    enabled = np.array([True, True, False])
    prices = np.array([[1.1, .9, .8], [1.1, 1.2, .8]])
    c = first_certificate_controller(accepted, enabled, prices)
    assert c['queried_panels'].tolist() == [2, 2]
    assert c['first_accepted'].tolist() == [True, False]
    np.testing.assert_array_equal(c['issue_cost'], [.9, 1.2])
    off = first_certificate_controller(accepted, np.zeros(3, dtype=bool), prices)
    assert not off['queried_panels'].any() and np.all(off['issue_cost'] == 1)
