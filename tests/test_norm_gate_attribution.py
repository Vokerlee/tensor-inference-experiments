from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from norm_gate_attribution import admissions, calibrations, costs, geometry, intervals, prices


def test_rank_one_geometry_reduces_to_universal_control():
    profile, spectrum = geometry(np.array([[1.,2.,3.],[2.,4.,6.]]))
    assert profile["nu"] == pytest.approx(1)
    assert profile["largest_fraction"] == pytest.approx(1)
    table = calibrations(profile)
    np.testing.assert_array_equal(table[2],table[1])
    assert spectrum[-1] == pytest.approx(70)


def test_orthogonal_rows_have_known_geometry_and_scaling_invariance():
    profile, _ = geometry(np.eye(16))
    scaled, _ = geometry(8*np.eye(16))
    assert profile["nu"] == pytest.approx(1/16)
    assert profile["largest_fraction"] == pytest.approx(1/16)
    assert scaled["nu"] == profile["nu"]
    assert scaled["largest_fraction"] == profile["largest_fraction"]
    assert np.all(calibrations(profile)[2] <= calibrations(profile)[1])


def test_zero_numerator_admits_all_banks():
    table = calibrations(dict(nu=1.,largest_fraction=1.))
    result = admissions(np.zeros((7,127)),[0.,1.],table)
    np.testing.assert_array_equal(result[0],np.full((3,3,2,127),7))
    assert not result[1].any()


def test_encoded_slots_and_price_change_at_actual_tail():
    valid, accepted, rejected, high = prices([16,2880,1152],1,1.)
    assert valid.sum() == 42
    assert high == 3312
    assert accepted[41] == pytest.approx(120/207)
    assert rejected == pytest.approx(219/207)


def test_costs_reverse_probability_interval_and_keep_invalid_counts_infinite():
    rates = intervals(np.zeros((2,3,3,2,127)))
    result = costs(rates,[16,2880,1152])
    assert result.shape == (2,3,3,2,2,3,127,3)
    assert np.isinf(result[:,:,:,:,1,:,42:]).all()
    assert np.all(np.diff(result[:,:,:,:,1,:,:42],axis=-1) >= 0)


def test_nonfinite_geometry_rejected():
    with pytest.raises(ValueError):
        geometry(np.array([[np.inf]]))
