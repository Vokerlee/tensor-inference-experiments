"""Closed calibration roots, competing tail bounds and acquisition choices."""

import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from norm_probe_ceiling import (
    admission_ceiling, calibration, coefficient_planes, cost_lower,
    prefix_prices, slots_for,
)


def test_optimized_calibration_has_a_known_closed_root():
    risk=math.exp(-(8-1-math.log(8))/2)
    assert calibration(1,risk,"optimized_mgf")==pytest.approx(8,rel=1e-13)


@pytest.mark.parametrize("count",[1,8,42,127])
def test_optimized_mgf_threshold_is_no_larger_than_closed_bound(count):
    for risk in (.05,.001):
        optimized=calibration(count,risk,"optimized_mgf")
        assert count<optimized<=calibration(count,risk,"hkz_closed")
        rate=(optimized-count-count*math.log(optimized/count))/2
        assert math.exp(-rate)<=risk*(1+1e-13)


@pytest.mark.parametrize("q,expected",[(4,0.25),(10,math.sqrt(10)*math.exp(-4.5))])
def test_mean_and_exponential_ceilings_each_win_a_known_case(q,expected):
    risk=math.exp(-(8-1-math.log(8))/2)
    ratio=math.sqrt(q/8)
    radius=ratio/(2-ratio)
    result=admission_ceiling(np.array([[radius*radius]]),1.,[1.],[.001],1,risk,"optimized_mgf")
    assert float(result[0,0,0])==pytest.approx(.001+.999*expected,rel=1e-12)


def test_zero_radius_is_a_separate_always_admitted_limit():
    result=admission_ceiling(np.zeros((1,1)),0.,[.01],[.001],8,.001,"hkz_closed")
    assert result.tolist()==[[[1.]]]


def test_impossible_good_event_uses_both_failure_budgets():
    result=admission_ceiling(np.array([[1.]]),1.,[.01],[.001],8,.01,"hkz_closed")
    assert 0<=result[0,0,0]<=.011


def test_signed_byte_plane_width_and_first_panel_capacity():
    assert coefficient_planes(1)==1 and coefficient_planes(192)==2
    assert coefficient_planes(1152)==3
    assert slots_for(1152,42,"bounded_signed_byte_planes")==126
    with pytest.raises(ValueError):
        prefix_prices((16,2880,1152),129,1.)


def test_selective_acquisition_can_help_when_always_probe_average_cannot():
    accept,reject,_=prefix_prices((1,256,256),8,1.)
    assert accept==.75 and reject==1.25
    values=cost_lower(np.array([0.,1.]),accept,reject)
    assert values.mean()==1 and np.minimum(1,values).mean()==.875


def test_width_selection_oracle_differs_from_one_fixed_width():
    values=cost_lower(np.array([[0.,1.],[1.,0.]]),.75,1.25)
    fixed=np.minimum(1,values).mean(axis=0).min()
    flexible=np.minimum(1,values).min(axis=1).mean()
    assert fixed==.875 and flexible==.75
