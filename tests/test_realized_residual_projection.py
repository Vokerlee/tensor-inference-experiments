"""Joint-output safety, scope limits and geometry anchors."""

from fractions import Fraction as F
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from realized_residual_projection import clamp, evaluate, linear_reference_interval, witnesses


def test_joint_reference_interval_can_recover_a_constant_residual():
    result = evaluate((F(1, 4), F(1, 4)), (0, 0), (1, 1), (1, 1), ((0, 1),))
    assert result['candidate'] == 0 and result['reference_interval'] == (F(1, 4), F(1, 4))
    assert result['corrected'] == result['reference'] == F(1, 4)


def test_relu_zero_crossing_uses_an_enclosing_interval():
    result = evaluate((-F(1, 4), F(3, 4)), (0, 1), (1, -1), (1, 1), ((0, 1),), 'relu')
    assert result['reference'] == 0
    assert result['squared_error']['joint_projection'] <= result['squared_error']['uncorrected']


def test_padding_and_plain_linear_sign_ambiguity_are_retained():
    records = witnesses()
    assert len(records['padding']) == 4
    assert records['linear_permutations'][0]['reference'] == F(1, 2)
    assert records['independent_preactivation']['modified_squared_error'] == F(1, 16)


def test_arithmetic_allowance_widens_before_clamping():
    interval, _ = linear_reference_interval(F(1, 8), [(1, 0)], [-F(1, 4)], ((0,),), F(1, 8))
    assert interval == (F(1, 4), F(1, 2))
    assert clamp(0, interval) == F(1, 4)


def test_unsupported_contracts_are_rejected():
    with pytest.raises(ValueError):
        evaluate((0,), (0,), (1,), (1,), ((0,),), 'silu')
    with pytest.raises(ValueError):
        evaluate((0, 0), (0, 0), (1, 0), (1, 0), ((0,),))
    with pytest.raises(ValueError):
        linear_reference_interval(0, [(1, 0)], [0], ((0,),), F(-1))
