"""Diagnose norm checks by normalization-ray and fixed-map ambiguity."""

import argparse
import gzip
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_packet_permutation_orbit import ROOT, gemm_results, wan_results
from audit_reused_prefix_joint_bound import BUDGETS, CACHE, FORMATS, measure, mode_matrix, tail_estimators
from prefix_receiver_direction import (GAINS, candidate_scale_table, controls, input_gain,
                                       observer_adversary, outward_bank, radial_pair, score)
from tail_measurement_gap import paid_service, probe_sweep
from prefix_tail_cell_reflection import search as finite_reflection


PRIOR=ROOT/'reports/statistics/2026-12-17-reused-prefix-joint'
BANK={}
HEADS=(0,4,16,None)
ACTIVE_SCHEDULE_HEAD=(0,4,16)


def estimate(anchor,weight,raw,codes):
    baseline=tail_estimators(anchor,weight,raw,codes)
    digest=sha256(weight.tobytes()).digest()
    values,basis=CACHE[digest]
    gram=np.array(baseline['source_gram'])
    epsilon=len(anchor)*1e-8
    energy=np.square(basis.T@anchor)
    adversary,witness=observer_adversary(weight,digest,anchor,gram,epsilon,baseline['observed_normalized_error'])
    x,e=(weight@np.column_stack((raw,codes-raw))).T
    r=anchor+x
    q=r+e
    n_r=float(r@r)+epsilon
    n_q=float(q@q)+epsilon
    inner=float(r@q)+epsilon
    oracle=max(0.,2.-2.*inner/np.sqrt(n_r*n_q))
    radial=radial_pair(weight,digest,anchor,gram,epsilon,BUDGETS)
    tested={}
    selected=input_gain(gram)
    for k in BUDGETS:
        multiplier=4*k**4/(4*k*k-1)
        info={}
        actual=baseline['decisions'][str(k)]['actual']
        for head in HEADS:
            if head is None:
                spectrum,anchor_energy=values,energy
            elif head==0:
                spectrum,anchor_energy=values[-1:],np.array([np.sum(energy)])
            else:
                spectrum=np.r_[values[-head-1],values[-head:]]
                anchor_energy=np.r_[np.sum(energy[:-head]),energy[-head:]]
            bets=[]
            for gamma in GAINS:
                key=digest,k,head,gamma
                if key not in BANK:
                    if len(BANK)>=1280:
                        BANK.clear()
                    BANK[key]=outward_bank(candidate_scale_table(spectrum,multiplier,gamma))
                upper=score(gram,anchor_energy,epsilon,BANK[key])
                signed=multiplier*(gamma*gamma*n_q-2*gamma*inner+n_r)-n_r
                assert upper>=signed-2e-9*(1.+abs(signed))
                bets.append((upper,gamma))
            base=bets[GAINS.index(1.)][0]
            picked=bets[GAINS.index(selected)][0]
            best,gamma=min(bets)
            allowance=1e-9*(1.+abs(base))
            item=dict(base=base,selected=min(picked,base),menu=best,menu_gain=gamma,
                      unscaled_guard=bool(base<-allowance),selected_guard=bool(min(picked,base)<-allowance),
                      menu_guard=bool(best<-allowance))
            assert actual or not item['menu_guard']
            info[str(head)]=item
        original=baseline['decisions'][str(k)]
        # Separate the guarantee's use of the original epsilon-augmented
        # direction from the observed visible output and the norm-only gate.
        tested[str(k)]=dict(
            actual=actual, exact_unscaled_affine=bool(original['exact_affine_test']<=0.),
            actual_augmented=bool(oracle*k*k<=1.),
            actual_compatible_model_fails=bool(adversary*k>1.+1e-9),
            scores=info)
    paid_profiles=probe_sweep(weight,digest,anchor,raw,codes-raw,epsilon,baseline['observed_normalized_error'],BUDGETS)
    baseline['ray_study']=dict(selected_gain=selected, true_augmented_squared=oracle,
                               paid_tail_projections=paid_profiles,
                               ambient_error=adversary, radial_pair=radial,
                               orientation_sha256=sha256(witness.astype('<f8').tobytes()).hexdigest()
                                                    if witness is not None else None,
                               decisions=tested)
    return baseline


def audit_case(vectors,codes,encode_permutation,error_at_receiver,layout_plan,**context):
    row=measure(vectors,codes,encode_permutation,error_at_receiver,layout_plan,estimator=estimate,**context)
    label,chosen=max((item for item in row['cases'].items() if item[0].startswith('natural')),
                     key=lambda item:item[1]['prefix_blocks'])
    tail=chosen['positions'][chosen['prefix_blocks']:]
    route,fmt=context['route'],context['fmt']
    weight=mode_matrix(context['maps'],route)
    finite=finite_reflection(context['raw'],route,fmt,context['unit'],context['source_shift'],weight,
                             context.get('bias'),tail,256,len(weight)*1e-8)
    np.testing.assert_allclose(chosen['observed_normalized_error'],finite['base'],atol=1e-12,rtol=1e-9)
    finite['switches']=[k for k in BUDGETS if finite['base']*k<=1. and finite['final']*k>1.]
    row['finite_code_and_gram']=dict(case=label,**finite)
    return row



def archived():
    document=json.loads((PRIOR/'index.json').read_bytes())
    item,=[entry for entry in document['files'] if entry['archive']=='evidence.zip']
    raw=(PRIOR/'evidence.zip').read_bytes()
    assert len(raw)==item['bytes'] and sha256(raw).hexdigest()==item['sha256']
    with ZipFile(PRIOR/'evidence.zip') as archive:
        return json.loads(gzip.decompress(archive.read('report.json.gz')))['records']


def verify_join(records):
    old_rows=archived()
    assert len(records)==len(old_rows)==240
    for new,old in zip(records,old_rows,strict=True):
        assert all(new[key]==old[key] for key in ('domain','identity','route','format'))
        for label,case in new['cases'].items():
            before=old['cases'][label]
            assert case['positions']==before['positions']
            assert case['prefix_blocks']==before['prefix_blocks']
            np.testing.assert_allclose(case['source_gram'],before['source_gram'],rtol=2e-11,atol=1e-13)
            for k,decision in case['decisions'].items():
                assert decision['passed']==before['decisions'][k]['passed']
                # Re-evaluating the original multiplier bank on the same
                # projections keeps its bound unless the prior selected
                # the cheaper independent norm constraint instead.
                for h in ACTIVE_SCHEDULE_HEAD:
                    a=case['ray_study']['decisions'][k]['scores'][str(h)]['base']
                    b=decision['bounds'][f'head_{h}_bank']
                    assert np.isclose(min(a,decision['bounds']['separate']),b,rtol=2e-9,atol=2e-10)


def summarize(rows):
    for route,fmt in sorted({(x['route'],x['format']) for x in rows}):
        region=[x for x in rows if (x['route'],x['format'])==(route,fmt)]
        for label in region[0]['cases']:
            if not label.startswith('natural/'):
                continue
            for k in (16,32,64):
                data=[x['cases'][label]['ray_study']['decisions'][str(k)] for x in region]
                counts=[sum(r[key] for r in data) for key in ('actual','actual_augmented','exact_unscaled_affine')]
                mismatch=sum(d['actual'] and d['actual_compatible_model_fails'] for d in data)
                comparisons=[tuple(sum(r['scores'][str(h)][key] for r in data)
                                   for key in ('unscaled_guard','selected_guard','menu_guard')) for h in HEADS]
                pairs=[x['cases'][label]['ray_study']['radial_pair'] for x in region]
                split=sum(p is not None and k in p['separated'] for p in pairs)
                probe_results=[]
                for width in ('4','16','32','64'):
                    measured=[x['cases'][label]['ray_study']['paid_tail_projections'][width]['decisions'][str(k)]
                              for x in region]
                    probe_results.append([sum(x[key] for x in measured) for key in
                                          ('verified_bank','full_covariance_bound','compatible_ambient_failure')])
                print(route,fmt,label,k,counts,'ambient_ambiguity',mismatch,'split_ray',split,
                      'ray',comparisons,'tail',probe_results,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    checks=controls()
    rows=list(chain(gemm_results(audit_case,formats=FORMATS),wan_results(audit_case)))
    verify_join(rows)
    summarize(rows)
    service=paid_service(rows)
    print(f"Compared {len(service)} paid tail-probe dispatch profiles.",flush=True)
    args.output.resolve().relative_to(ROOT/'results')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'report.json.gz').write_bytes(gzip.compress(
        json.dumps(dict(records=rows,controls=checks,service=service),allow_nan=False).encode(),mtime=0))
    print(f'Checked {checks} ray controls and {len(rows)} matched input/format pairs.',flush=True)


if __name__=='__main__':
    main()
