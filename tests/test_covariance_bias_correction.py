"""Required harmful-correction and strong-baseline controls."""

from fractions import Fraction as F
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from covariance_bias_correction import evaluate, shrink


def test_uncertain_covariance_sign_abstains_instead_of_introducing_error():
    record = evaluate((0, F(1, 2)), (1, 0), (1, 0), ((0, 1),))
    assert record['covariance_interval'] == (F(1, 8), F(1, 8))
    assert record['full_shift'] == 0
    assert record['mse']['uncorrected'] == record['mse']['full_guard'] == 0
    assert record['mse']['unguarded_covariance'] == F(1, 64)


def test_valid_stochastic_improvement_can_still_lose_to_rne():
    record = evaluate((F(1, 2), F(1, 2)), (1, 0), (1, 0), ((0, 1),))
    assert record['mse']['uncorrected'] == F(5, 16)
    assert record['mse']['full_guard'] == F(1, 4)
    assert record['mse']['rne'] == F(1, 16)


def test_finite_probability_bias_requires_original_reference_interval():
    record = evaluate((F(7, 16),), (1,), (1,), ((0,),))
    assert record['probability_numerators'] == [1]
    assert record['bias'] == F(15, 256)
    assert record['mse']['covariance_guard'] - record['mse']['uncorrected'] == F(27, 2048)
    assert record['full_interval'] == (F(15, 256), 0)
    assert record['mse']['full_guard'] <= record['mse']['uncorrected']


def test_invalid_partition_and_negative_radius_are_rejected():
    with pytest.raises(ValueError):
        evaluate((0, 0), (1, 0), (1, 0), ((0,),))
    with pytest.raises(ValueError):
        shrink(F(1), F(-1))


def test_deterministic_law_has_zero_variance_and_pointwise_full_correction():
    record = evaluate((F(5, 8),), (1,), (1,), ((0,),), rounding='rne')
    assert record['probability_numerators'] == [4]
    assert record['variance'] == [0] and record['beta'] == [F(3, 8)]
    assert record['mse']['uncorrected'] == record['mse']['rne']
    assert record['mse']['full_guard'] == record['mse']['exact_bias_oracle'] == 0
    assert record['mse']['covariance_guard'] == record['mse']['uncorrected']


def test_independent_replay_accepts_degenerate_rne_law_without_coin_draws():
    from audit_covariance_bias_correction import audit_case
    from probe_covariance_bias_correction import serializable

    record = dict(index=0, domain='scalar_finite_bias', rounding='rne',
        **evaluate((F(-7, 16),), (1,), (1,), ((0,),), rounding='rne'))
    *_, outcomes = audit_case(serializable(record))
    assert outcomes == 1
