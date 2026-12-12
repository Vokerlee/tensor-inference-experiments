"""Empirical precision information under operator-held-out discovery controls.

No new weights, sources, random draws or receiving products. This reuses
numerical local-error labels; it is not native, final-task or risk certification.
"""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, round_bf16
from empirical_precision_transfer import evaluate
from experiment_evidence import source_provenance, save_report
from probe_norm_probe_sampling import capsule
from probe_receiver_witness_headroom import quantize


ROOT=Path(__file__).resolve().parents[1]
PARENTS=('2026-12-11-full-output-inputs','2026-12-11-full-output-opportunity','2026-12-12-pairing-class-floor')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.resolve().relative_to(ROOT/'results')
    args.output.mkdir(parents=True,exist_ok=False)
    provenance=source_provenance(ROOT,(Path(__file__).name,'empirical_precision_transfer.py',
        'probe_norm_probe_sampling.py','probe_receiver_witness_headroom.py',
        'array_evidence_audit.py','experiment_evidence.py'))
    parents=[capsule(name) for name in PARENTS]
    (inputs,iz),(_,oz),(_,fz)=parents
    old=json.loads(oz.read('report.json'));floor=json.loads(fz.read('report.json'))
    assert old['status']==floor['status']=='complete'
    assert all(json.loads(z.read('audit.json'))['status']=='passed' for z in (oz,fz))
    assert old['bits']==floor['bits']==[4,6,8]
    budgets=[str(v) for v in old['relative_budgets']]
    assert budgets==['0.005','0.01','0.02','0.05']
    report=dict(status='running',scope=__doc__,**provenance,cases=[],
        parents={name:m['capsule_sha256'] for name,(m,_) in zip(PARENTS,parents,strict=True)},
        bits=[4,6,8,16],budgets=budgets,training='Leave one whole receiving weight operator out; one factor shared across precisions',
        reference='Retained numerical fixed-W8 linear outputs, not native or task quality',
        calibration_is_exploratory_not_independent_confirmation=True,
        statistical_or_pointwise_guarantee=False,physical_energy_or_speed_validated=False,
        new_weights_sources_randomness_or_receiving_products=False,
        payload_scope='Logical source bits only: excludes headers, observer work, packing, rereads and physical transactions')
    save_report(args.output/'report.json',report)
    plain,weighted,targets,groups,widths,case_ids,row_ids=[],[],[],[],[],[],[]
    assert len(inputs['cases'])==len(old['cases'])==len(floor['cases'])==8
    for spec,previous,bounds in zip(inputs['cases'],old['cases'],floor['cases'],strict=True):
        index=spec['index'];assert previous['index']==bounds['index']==index
        assert previous['fixed_weight_identity']==bounds['fixed_weight_identity']
        x=round_bf16(np.load(io.BytesIO(iz.read(spec['source'])),allow_pickle=False)).astype(float)
        assert array_identity(x)==spec['baseline_source_identity']
        raw=fz.read(bounds['statistics']);assert sha256(raw).hexdigest()==bounds['statistics_sha256']
        with np.load(io.BytesIO(raw),allow_pickle=False) as arrays:
            code_diag=arrays['column_code_squared']
            observed=arrays['observed_squared']
        exponent=np.repeat(previous['weight_pot_exponents'],256)[:x.shape[1]]
        diagonal=np.ldexp(code_diag.astype(float),2*exponent)
        np.testing.assert_allclose(diagonal.sum(),float(F(bounds['weight_squared'])),rtol=1e-14,atol=0)
        raw=oz.read(previous['statistics']);assert sha256(raw).hexdigest()==previous['statistics_sha256']
        with np.load(io.BytesIO(raw),allow_pickle=False) as arrays:
            reference=arrays['reference_squared']
            prior_error=arrays['rne_error_squared']
        source_energy=np.square(x).sum(axis=1)
        weighted_energy=(np.square(x)*diagonal).sum(axis=1)
        assert np.all(reference>0) and np.all(source_energy>0) and np.all(weighted_energy>0)
        s,w,y=[],[],[]
        for b,bits in enumerate((4,6,8)):
            q=np.concatenate([quantize(x[:,k:k+256],bits,1)[0] for k in range(0,x.shape[1],256)],axis=1)
            residual_squared=np.square(q-x)
            error=np.array([float(F(str(v))) for v in observed[b]])
            np.testing.assert_allclose(error,prior_error[b],rtol=2e-11,atol=0)
            s.append(residual_squared.sum(axis=1)/source_energy)
            w.append((residual_squared*diagonal).sum(axis=1)/weighted_energy)
            y.append(error/reference)
        plain.extend(np.stack(s,axis=1));weighted.extend(np.stack(w,axis=1));targets.extend(np.stack(y,axis=1))
        groups.extend([spec['weight_index']]*len(x));widths.extend([x.shape[1]]*len(x))
        case_ids.extend([index]*len(x));row_ids.extend(range(len(x)))
        report['cases'].append(dict(index=index,family=spec['family'],operator=spec['weight_index'],
            shape=bounds['shape'],fixed_weight_identity=bounds['fixed_weight_identity'],
            source_identity=array_identity(x),diagonal_identity=array_identity(diagonal),rows=len(x)))
    assert len(targets)==352 and set(groups)=={0,1,2,3}
    summaries,decisions=evaluate({'source':plain,'diagonal':weighted},targets,groups,widths,budgets)
    filename='observations.npz'
    np.savez_compressed(args.output/filename,source_scores=np.asarray(plain),diagonal_scores=np.asarray(weighted),
        targets=np.asarray(targets),operators=np.array(groups,dtype=np.int8),widths=np.array(widths,dtype=np.int32),
        case_ids=np.array(case_ids,dtype=np.int8),row_ids=np.array(row_ids,dtype=np.int16),decisions=np.array(decisions,dtype=np.int8))
    report.update(status='complete',rows=352,row_bit_cases=1056,policies=summaries,
        statistics=filename,statistics_sha256=sha256((args.output/filename).read_bytes()).hexdigest())
    save_report(args.output/'report.json',report)
    for record in summaries:
        print(json.dumps(record),flush=True)
    for _,archive in parents:archive.close()


if __name__=='__main__':main()
