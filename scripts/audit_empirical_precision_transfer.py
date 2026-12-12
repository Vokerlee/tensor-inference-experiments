"""Independent source-score and exact saved-value policy replay.

No new producer/core imports, receiving products or reference inference.
Numerical source-score checks and exact policy decisions have separate scopes.
"""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, round_bf16
from experiment_evidence import save_report
from probe_norm_probe_sampling import capsule


def independent_quantizer(x,bits):
    maximum=np.abs(x).max(axis=1)
    exponent=np.frexp(maximum)[1]-bits
    exponent=np.where(maximum==0,0,exponent)
    for _ in range(3):
        exponent+=maximum>np.ldexp(np.full(len(x),2**(bits-1)-1,dtype=float),exponent)
    scale=np.exp2(exponent)[:,None]
    scaled=x/scale
    lower=np.floor(scaled)
    fraction=scaled-lower
    codes=lower+((fraction>.5)|((fraction==.5)&(lower.astype(np.int64)%2!=0)))
    assert np.abs(codes).max(initial=0)<=2**(bits-1)-1
    return codes*scale


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    raw=(args.directory/'report.json').read_bytes();report=json.loads(raw)
    assert report['status']=='complete' and report['bits']==[4,6,8,16]
    stats_raw=(args.directory/report['statistics']).read_bytes()
    assert sha256(stats_raw).hexdigest()==report['statistics_sha256']
    with np.load(io.BytesIO(stats_raw),allow_pickle=False) as data:
        arrays={name:data[name] for name in data.files}
    names=('2026-12-11-full-output-inputs','2026-12-11-full-output-opportunity','2026-12-12-pairing-class-floor')
    parents=[capsule(name) for name in names]
    assert report['parents']=={n:m['capsule_sha256'] for n,(m,_) in zip(names,parents,strict=True)}
    (inputs,iz),(_,oz),(_,fz)=parents
    old=json.loads(oz.read('report.json'));floor=json.loads(fz.read('report.json'))
    offset=0
    for spec,previous,bounds,current in zip(inputs['cases'],old['cases'],floor['cases'],report['cases'],strict=True):
        x=round_bf16(np.load(io.BytesIO(iz.read(spec['source'])),allow_pickle=False)).astype(float)
        assert current['index']==previous['index']==bounds['index']==spec['index']
        assert current['source_identity']==array_identity(x)==spec['baseline_source_identity']
        assert current['fixed_weight_identity']==previous['fixed_weight_identity']==bounds['fixed_weight_identity']
        assert current['operator']==spec['weight_index'] and current['shape']==bounds['shape']
        assert current['family']==spec['family'] and current['rows']==len(x)
        with np.load(io.BytesIO(fz.read(bounds['statistics'])),allow_pickle=False) as data:
            code_diag=data['column_code_squared'];observed=data['observed_squared']
        diagonal=np.concatenate([np.ldexp(code_diag[k:k+256].astype(float),2*e)
            for k,e in zip(range(0,x.shape[1],256),previous['weight_pot_exponents'],strict=True)])
        assert current['diagonal_identity']==array_identity(diagonal)
        with np.load(io.BytesIO(oz.read(previous['statistics'])),allow_pickle=False) as data:
            reference=data['reference_squared']
        source_den=[math.fsum(float(v)**2 for v in row) for row in x]
        weighted_den=[math.fsum(float(v)**2*float(d) for v,d in zip(row,diagonal,strict=True)) for row in x]
        assert all(v>0 for v in source_den+weighted_den) and np.all(reference>0)
        s,w,y=[],[],[]
        for b,bits in enumerate((4,6,8)):
            q=np.concatenate([independent_quantizer(x[:,k:k+256],bits) for k in range(0,x.shape[1],256)],axis=1)
            delta=q-x
            s.append([math.fsum(float(v)**2 for v in row)/den for row,den in zip(delta,source_den,strict=True)])
            w.append([math.fsum(float(v)**2*float(d) for v,d in zip(row,diagonal,strict=True))/den
                      for row,den in zip(delta,weighted_den,strict=True)])
            y.append([float(F(str(v)))/float(den) for v,den in zip(observed[b],reference,strict=True)])
        selection=slice(offset,offset+len(x))
        for name,value in [('source_scores',s),('diagonal_scores',w)]:
            np.testing.assert_allclose(arrays[name][selection],np.asarray(value).T,rtol=2e-13,atol=0)
        np.testing.assert_array_equal(arrays['targets'][selection],np.asarray(y).T)
        assert np.all(arrays['operators'][selection]==spec['weight_index'])
        assert np.all(arrays['widths'][selection]==x.shape[1])
        assert np.all(arrays['case_ids'][selection]==spec['index'])
        np.testing.assert_array_equal(arrays['row_ids'][selection],np.arange(len(x)))
        offset+=len(x)
    assert offset==report['rows']==352 and report['row_bit_cases']==1056
    target=[[F(float(v)) for v in row] for row in arrays['targets']]
    operators=arrays['operators'].tolist();widths=arrays['widths'].tolist();bits=(4,6,8,16)
    expected_keys={(s,g,c,e) for s in ('source','diagonal') for g in range(4)
                   for c in ('unit','training_max') for e in ('1/200','1/100','1/50','1/20')}
    seen=set()
    assert len(report['policies'])==len(arrays['decisions'])==64
    for number,record in enumerate(report['policies']):
        group=record['held_out_operator'];epsilon=record['epsilon'];calibration=record['calibration'];name=record['score']
        key=(name,group,calibration,epsilon);assert key not in seen;seen.add(key)
        score=[[F(float(v)) for v in row] for row in arrays[name+'_scores']]
        train=[i for i,g in enumerate(operators) if g!=group];test=[i for i,g in enumerate(operators) if g==group]
        factor=F(1)
        if calibration=='training_max':
            if any(not score[i][b] and target[i][b] for i in train for b in range(3)):factor=None
            else:factor=max([F(1)]+[target[i][b]/score[i][b] for i in train for b in range(3) if score[i][b]])
        assert record['multiplier']==(str(factor) if factor is not None else None)
        threshold=F(epsilon)**2
        actions=[-1]*352
        for i in test:
            admitted=[] if factor is None else [b for b in range(3) if score[i][b]*factor<=threshold]
            actions[i]=min(admitted) if admitted else 3
        np.testing.assert_array_equal(arrays['decisions'][number],actions)
        counts=[sum(actions[i]==b for i in test) for b in range(4)]
        bad=[sum(target[i][b]>threshold for i in test) for b in range(3)]+[0]
        fixed=min([b for b in range(3) if not any(target[i][b]>threshold for i in train)]+[3])
        oracle={i:min([b for b in range(3) if target[i][b]<=threshold]+[3]) for i in test}
        expected=dict(training_rows=len(train),test_rows=len(test),action_counts=counts,
            unsafe_rows=sum(actions[i]!=3 and target[i][actions[i]]>threshold for i in test),
            fixed_mode_unsafe_rows=bad,source_payload_bits=sum(widths[i]*bits[actions[i]] for i in test),
            bf16_payload_bits=sum(widths[i]*16 for i in test),trained_fixed_bits=bits[fixed],
            trained_fixed_unsafe_rows=bad[fixed],trained_fixed_payload_bits=sum(widths[i]*bits[fixed] for i in test),
            oracle_payload_bits=sum(widths[i]*bits[oracle[i]] for i in test),
            matched_rate_expected_unsafe_rows=str(sum((F(counts[b]*bad[b],len(test)) for b in range(4)),F())),
            decision_index=number)
        assert all(record[k]==v for k,v in expected.items())
    assert seen==expected_keys
    save_report(args.directory/'audit.json',dict(status='passed',source_rows=352,row_bit_cases=1056,
        policies=64,all_observations_and_decisions_checked=True,source_score_replay_rtol=2e-13,
        policy_replay='Exact rational decisions on saved numerical observations; no statistical certification',
        report_sha256=sha256(raw).hexdigest(),auditor_sha256=sha256(Path(__file__).read_bytes()).hexdigest()))
    for _,archive in parents:archive.close()
    print('Independent source and exact-policy replay passed: 352 rows, 1056 cases, 64 held-out policies')


if __name__=='__main__':main()
