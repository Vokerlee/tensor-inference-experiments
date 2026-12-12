from fractions import Fraction as F
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from empirical_precision_transfer import choose, evaluate, fit_multiplier


def test_held_out_targets_cannot_change_training_or_actions():
    scores = [[F(1,100),0,0],[F(1,100),0,0],[F(1,100),0,0]]
    first, a = evaluate({'s':scores},scores,[0,0,1],[4,4,4],['1/5'])
    changed = [scores[0],scores[1],[100,100,100]]
    second, b = evaluate({'s':scores},changed,[0,0,1],[4,4,4],['1/5'])
    indices = [r['decision_index'] for r in first if r['held_out_operator']==1]
    assert all(a[i]==b[i] for i in indices)
    assert all(second[i]['multiplier']==first[i]['multiplier'] for i in indices)


def test_zero_proxy_with_training_error_fails_closed():
    assert fit_multiplier([[0,1,1]],[[F(1,2),1,1]],[0]) is None
    assert choose([0,0,0],None,F(1)) == 3


def test_nonmonotone_precision_and_matched_rate_control():
    assert choose([F(1,100),F(1,2),F(1,100)],F(1),F(1,25))==0
    records, decisions=evaluate({'s':[[0,0,0],[1,1,1]]},[[1,1,1],[0,0,0]],[0,1],[8,8],['1/2'])
    r=next(r for r in records if r['held_out_operator']==0 and r['calibration']=='unit')
    assert r['unsafe_rows']==1 and r['matched_rate_expected_unsafe_rows']=='1'
    assert r['source_payload_bits']==32 and r['bf16_payload_bits']==128
    assert decisions[r['decision_index']]==[0,-1]


def test_invalid_domains_are_rejected():
    with pytest.raises(ValueError):
        evaluate({'s':[[0,0,0]]},[[0,0,0]],[0],[1],['1/2'])
    with pytest.raises(ValueError):
        evaluate({'s':[[-1,0,0],[0,0,0]]},[[0,0,0],[0,0,0]],[0,1],[1,1],['1/2'])
    with pytest.raises(ValueError):
        evaluate({'s':[[0,0,0],[0,0,0]]},[[0,0,0],[0,0,0]],[0,1],[1,1],['-1/2'])
