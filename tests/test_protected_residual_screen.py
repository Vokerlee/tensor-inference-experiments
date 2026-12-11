import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from geometry_priced_admission import log_tail, prices
from paired_probe_payback import lower_calibration
from protected_residual_screen import POLICIES, controls, costs, decisions, left_basis
from probe_bank_preparation import preparation_profiles


def test_generic_control_agrees_with_existing_scalar_calibration():
    for count in (55, 63):
        for risk in (.01, .01 / 64):
            lower = lower_calibration(count, risk)
            for energy in (0., .1, .5, 1., 10., 100.):
                root_test = energy <= lower
                cdf_test = log_tail(energy / count, 1., 1., count) <= math.log(risk)
                assert root_test == cdf_test


def test_rank_deficiency_produces_a_valid_projector_without_free_rank_pricing():
    q = left_basis(np.array([[1., 2.], [2., 4.]]))
    p = q @ q.T
    np.testing.assert_allclose(p @ p, p, atol=1e-14)
    assert np.count_nonzero(np.linalg.norm(q, axis=0)) == 1


def test_pilot_basis_does_not_depend_on_validation_observations():
    error = np.arange(24.).reshape(4, 6)
    observation = np.arange(4 * 63.).reshape(1, 4, 63)
    changed = observation.copy()
    changed[:, :, 8:] *= -100
    before = controls(error, observation, np.zeros(1))
    after = controls(error, changed, np.zeros(1))
    np.testing.assert_array_equal(before['pilot_basis'], after['pilot_basis'])


def test_exact_protected_rank_one_error_has_zero_remaining_energy():
    error = np.array([[1., 2.], [2., 4.]])
    observation = np.tile((error @ np.ones(2))[:, None], (1, 63))[None]
    result = controls(error, observation, np.zeros(1))
    assert np.isclose(result['protected_energy'][2, 0], np.square(error).sum())
    assert result['residual_observation_upper'][2, 0] < 1e-24


def test_rank_zero_prices_match_the_missing_strong_baseline():
    accepted = np.zeros((len(POLICIES), 2, 4, 2), dtype=bool)
    accepted[..., 0] = True
    issue, program, _ = costs((16, 2880, 1152), 1024, accepted)
    old_issue, old_program, _ = prices((16, 2880, 1152), 1024, accepted[0], 0)
    np.testing.assert_array_equal(issue[0, 0], old_issue)
    np.testing.assert_array_equal(program[0, 0], old_program)


def test_source_projection_axis_and_adjoint_programming_are_paid():
    accepted = np.ones((len(POLICIES), 2, 4, 1), dtype=bool)
    issue, program, plans = costs((16, 2880, 1152), 1024, accepted)
    i = next(i for i, p in enumerate(POLICIES) if p.name == 'pilot_basis_r2')
    plan = plans[2 * i + 1]
    assert plan['source_projection_issues'] == 46
    assert plan['adjoint_issues'] == 414
    assert plan['dynamic_source_program_bytes'] == 753664
    assert program[i, 1, 0, 3, 0, 0] > 753664
    assert issue[i, 1, 0, 3, 0] > issue[0, 1, 0, 3, 0]


def test_zero_candidate_norm_never_gets_a_relative_error_admission():
    a = np.zeros((len(POLICIES), 1))
    admitted, _ = decisions(a, a, 0., 64)
    assert not admitted.any()


def test_preparation_pays_both_orientations_and_a_trailing_unused_bank():
    issue_only, row, column, pooled, trailing, row_pool = preparation_profiles((16, 2880, 1152), 1024)
    assert row['preparation_issues'] == 13041
    assert row['preparation_fraction'] == issue_only['preparation_fraction'] == 63 / 1024
    assert column['preparation_issues'] == 25920
    assert pooled['preparation_fraction'] == column['preparation_fraction'] / 2
    assert trailing['preparation_fraction'] == column['preparation_fraction']
    assert trailing['last_unused_banks'] == 1
    assert pooled['pending_bank_bytes'] == 725760
    assert pooled['prepared_result_reservation_bytes'] == 1474560
    assert row_pool['preparation_fraction'] == row['preparation_fraction']
    assert row_pool['additional_program_bytes_per_group'] == row['additional_program_bytes_per_group'] / 2
    assert pooled['additional_program_bytes_per_group'] < row_pool['additional_program_bytes_per_group']


def test_packed_independent_sign_banks_retain_their_separate_integer_products():
    w = np.array([[1, -2, 3], [4, 1, -1]], dtype=np.int64)
    a = np.array([[1, 1], [-1, 1]], dtype=np.int64)
    b = np.array([[-1, 1], [1, 1]], dtype=np.int64)
    packed = w.T @ np.c_[a, b]
    np.testing.assert_array_equal(packed[:, :2], w.T @ a)
    np.testing.assert_array_equal(packed[:, 2:], w.T @ b)


def test_future_independent_bank_survives_a_small_adaptive_input_witness():
    signs = np.array([[a, b] for a in (-1, 1) for b in (-1, 1)])
    reused, fresh = [], []
    for first in signs:
        error = np.array([first[1], -first[0]])
        reused.append((error @ first) ** 2)
        fresh.extend((error @ second) ** 2 for second in signs)
    assert not any(reused)
    assert fresh.count(0) == fresh.count(4) == 8
