import itertools
import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from geometry_priced_admission import log_tail, prices, source_geometry


def test_geometry_distinguishes_the_exact_hand_example():
    assert log_tail(2., 4., 1., 60) <= -19 * math.log(2)
    assert log_tail(2., 4., 4., 60) > -19 * math.log(2)


def test_all_small_sign_states_obey_the_fixed_count_cdf_bound():
    # Exact complete sign population; two independent probes, not Monte Carlo.
    for e in [np.eye(2), np.array([[1., 1.]]), np.array([[1., -2.], [2., 1.]])]:
        signs = np.array(list(itertools.product((-1., 1.), repeat=e.shape[1])))
        energy = np.square(signs @ e.T).sum(axis=1)
        means = np.array([(x + y) / 2 for x in energy for y in energy])
        mu = float(np.square(e).sum()); cap = float(np.linalg.norm(e, 2) ** 2)
        for a in sorted(set(means[means < mu])):
            assert np.mean(means <= a) <= math.exp(log_tail(float(a), mu, cap, 2)) + 1e-14


def test_bf16_native_gram_is_bounded_and_exact_zero_is_supported():
    d = np.array([[1., .5, -.25], [-.5, 1., .125]])
    result = source_geometry(d)
    assert result['gram_upper'] >= np.linalg.norm(d, 2) ** 2
    assert result['frobenius_upper'] >= np.square(d).sum()
    assert source_geometry(np.zeros((2, 3)))['gram_upper'] == 0


def test_inexact_or_unsupported_residuals_are_rejected():
    with pytest.raises(ValueError):
        source_geometry(np.array([[.1]]))
    with pytest.raises(ValueError):
        source_geometry(np.array([[2. ** -80]]))


def test_zero_target_never_passes_and_zero_operator_is_a_separate_case():
    assert log_tail(0., 0., 0., 63) == 0
    assert log_tail(0., 1., 0., 63) == -math.inf
    assert log_tail(1., 1., 1., 63) == 0
    assert math.isfinite(log_tail(0., 1., 1e-30, 63))


def test_full_candidate_is_paid_on_rejection_and_dynamic_gram_is_not_amortized():
    issue, program, plan = prices((16, 2880, 1152), 1024, np.array([True, False]), 1)
    assert np.isclose(issue[1] - issue[0], 1.)
    assert plan['dynamic_gram_program_bytes'] == 753664
    assert program[0, 0] >= 753664
    assert plan['groups'] == 64


def test_unprofitable_geometry_is_off_before_work():
    issue, program, plan = prices((128, 768, 192), None, np.array([True, False]), 1)
    assert not plan['enabled']
    assert np.all(issue == 1) and not program.any()
