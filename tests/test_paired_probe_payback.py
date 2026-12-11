import itertools
import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from paired_probe_payback import acceptance_interval, lower_calibration, native_prices, service_interval


def test_known_binary_divergence_root_and_positive_threshold_floor():
    divergence=.25*math.log(.5)+.75*math.log(1.5)
    assert lower_calibration(10,math.exp(-10*divergence),2)==pytest.approx(5,rel=1e-12)
    assert lower_calibration(1,.5,3)==0
    assert lower_calibration(42,.001,3)>0
    assert lower_calibration(7,.001,1)==7


@pytest.mark.parametrize("count",[8,16,32,42,63])
def test_exact_cancelling_sign_vector_obeys_lower_tail_bound(count):
    # F=(1,1): each normalized energy is 0 or 2 with equal probability.
    for risk in (.05,.01,.001):
        threshold=lower_calibration(count,risk)
        probability=sum(math.comb(count,k) for k in range(count+1) if 2*k<threshold)/2**count
        assert probability<=risk+1e-14


def test_cantelli_envelope_covers_exact_shared_sign_enumeration():
    e=np.array([[1.,-1.]])
    y=np.array([[1.,1.]])
    for tolerance in (.1,.5,1.,2.,8.):
        lower,upper,probes=1.,3.,3
        count=total=0
        for entries in itertools.product((-1.,1.),repeat=2*probes):
            r=np.array(entries).reshape(probes,2)
            count+=bool(np.square(e@r.T).sum()/lower<=tolerance**2*np.square(y@r.T).sum()/upper)
            total+=1
        interval=acceptance_interval(float(np.square(e).sum()),float(np.square(y).sum()),tolerance,lower,upper,probes)
        assert interval[0]-1e-14<=count/total<=interval[1]+1e-14


def test_fresh_projection_preparation_is_paid_to_both_branches():
    ideal_a,ideal_r,_=native_prices([16,2880,1152],42,1.,None)
    fresh_a,fresh_r,profile=native_prices([16,2880,1152],42,1.,1)
    assert fresh_a-ideal_a==pytest.approx(42/16)
    assert fresh_r-ideal_r==pytest.approx(42/16)
    assert profile["slots"]==126
    assert profile["high_phase_argument_bytes"]<2*1024**2
    assert (ideal_r-1)/(ideal_r-ideal_a)==pytest.approx(46/99)


def test_two_high_streams_cannot_save_convnext_even_with_perfect_admission():
    accepted,rejected,_=native_prices([128,768,192],42,1.,None)
    assert accepted==1.5
    np.testing.assert_array_equal(service_interval([0.,1.],accepted,rejected),[1.5,2.])


def test_service_interval_reverses_probability_bounds():
    np.testing.assert_allclose(service_interval([.2,.8],.5,1.5),[.7,1.3])
