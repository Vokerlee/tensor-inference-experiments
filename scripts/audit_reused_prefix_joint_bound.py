"""Use an already scheduled wide prefix and shared same-map tail geometry."""

import argparse
import gzip
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path

import numpy as np

from audit_packet_permutation_orbit import ROOT, DIVISORS, PACKET_WIDTH, gemm_results, wan_results
from reused_prefix_dispatch import service_controls, service_grid
from reused_prefix_joint_bound import (controls, diagonal_dual, evaluate_bank, isotropic, outward_bank,
                                       separate, spectrum, static_bank)


CACHE = {}
BANKS = {}
BUDGETS = (8,16,32,64,128)
HEADS = (0,4,16,None)
FORMATS = ("int4","int8","e2m1","e4m3")


def mode_matrix(maps, route):
    if route == 'gemm':
        return maps[0][0]
    return np.concatenate([r-l for l,r in zip(*maps,strict=True)], axis=1)


def tail_estimators(anchor, weight, raw, codes):
    digest=sha256(weight.tobytes()).digest()
    if digest not in CACHE:
        CACHE[digest]=spectrum(weight)
    values,vectors=CACHE[digest]
    moment=np.column_stack((raw,codes-raw))
    gram=moment.T@moment
    x,e=(weight@moment).T
    signal=anchor+x
    h=signal+e
    size=len(anchor)
    epsilon=size*1e-8
    normalize=lambda v:v/np.sqrt(float(v@v)+epsilon)
    actual=float(np.linalg.norm(normalize(signal)-normalize(h)))
    norm=float(signal@signal)
    delta=float(e@e)
    anchor_norm=float(np.linalg.norm(anchor))
    data={}
    for head in HEADS:
        # The isotropic profile never needs a projection. The projected
        # profiles share the full tail moment, but pay for useful anchor
        # projections and use conservative eigenvalue bins.
        axes=len(anchor) if head is None else head
        if axes>0:
            coords=vectors[:, -axes:].T@anchor
            padded=np.r_[np.sqrt(max(0.,anchor_norm**2-float(coords@coords))),coords] \
                   if axes<len(anchor) else coords
        else:
            padded=np.array((anchor_norm,))
        if head is None:
            data[head]=(values,np.square(padded))
        elif head==0:
            data[head]=(values[-1:],np.square(padded))
        else:
            data[head]=(np.r_[values[-axes-1],values[-axes:]],np.square(padded))
    decisions={}
    for k in BUDGETS:
        multiplier=4*k**4/(4*k*k-1)
        true=actual*k<=1
        exact=multiplier*delta-norm-epsilon
        independent=separate(gram,anchor_norm,values[-1],multiplier,epsilon)
        lo,hi,tight=isotropic(gram,anchor_norm,values[-1],multiplier,epsilon)
        allowance=1e-9*(1.+abs(exact)+abs(independent))
        assert exact<=hi+allowance and hi<=independent+allowance
        variants={'separate':float(independent),'joint_isotropic':float(hi),
                  'true_reference_spectral':float(multiplier*values[-1]*gram[1,1]-norm-epsilon)}
        for head,inputs in data.items():
            value=diagonal_dual(gram,*inputs,multiplier,epsilon)
            assert exact<=value+allowance
            key=f'head_{head}' if head is not None else 'full_covariance'
            variants[key]=float(min(value,hi))
            if head is not None:
                bank_key=digest,k,head
                if bank_key not in BANKS:
                    BANKS[bank_key]=outward_bank(static_bank(inputs[0],multiplier))
                bank_value=evaluate_bank(gram,inputs[1],epsilon,BANKS[bank_key])
                assert exact <= bank_value+allowance
                variants[f'{key}_bank']=float(min(bank_value,independent))
        accepted={name:bool(score<-allowance) for name,score in variants.items()}
        assert true or not any(accepted.values())
        decisions[str(k)]=dict(actual=bool(true), exact_affine_test=float(exact), bounds=variants,
                               passed=accepted, isotropic_attains_separate=bool(tight))
    return dict(observed_normalized_error=actual,reference_energy=norm,error_energy=delta,
                prefix_norm=anchor_norm,source_gram=gram.tolist(),tail_spectral=float(values[-1]),decisions=decisions)


def measure(vectors, codes, encode_permutation, error_at_receiver, layout_plan, *, route, maps, bias=None, estimator=tail_estimators, **context):
    base_error,base_reference=error_at_receiver(vectors,codes)
    base_realized=[k for k in DIVISORS if base_reference>0 and k*base_error<=base_reference]
    weight=mode_matrix(maps,route)
    source=vectors.ravel()
    encoded=codes.ravel()
    blocks=tuple(i for i in range(0,len(source),PACKET_WIDTH) if np.any(weight[:,i:i+PACKET_WIDTH]))
    assert len(source)%PACKET_WIDTH==0 and len(blocks)>=2
    orders={'natural':blocks}
    static=tuple(sorted(blocks,key=lambda i:(-np.sum(weight[:,i:i+PACKET_WIDTH]**2),i)))
    orders['energy_first']=static
    cases={}
    for name,order in orders.items():
        cuts=(1,len(order)-1) if route=='gemm' else (len(order)//2,3*len(order)//4)
        for chosen in cuts:
            prefix=np.concatenate([np.arange(i,i+PACKET_WIDTH) for i in order[:chosen]])
            tail=np.concatenate([np.arange(i,i+PACKET_WIDTH) for i in order[chosen:]])
            anchor=weight[:,prefix]@source[prefix]
            if bias is not None:
                anchor=anchor+bias
            result=estimator(anchor,weight[:,tail],source[tail],encoded[tail])
            # Resident-operand, shared vector-station model. Start after
            # the last shared wide prefix has retired. Check only a lower
            # service cost, charging no encoding/transfer/compute stalls.
            products={}
            b=len(order)-chosen
            for key,head in (('separate',0),('joint_isotropic',0),('head_4',4),('head_16',16),('head_0_bank',0),('head_4_bank',4),('head_16_bank',16),
                             ('full_covariance',len(anchor))):
                products[key]=len(tail)*(2 if key=='separate' else 3)+(head+1)*len(anchor)+head
            result.update(prefix_blocks=chosen,tail_blocks=b,lower_observer_products=products,
                          anchor_return_bytes=4*len(anchor),positions=list(order))
            cases[f'{name}/{chosen}']=result
    return dict(base_error=base_error,base_reference=base_reference,realized=base_realized,cases=cases)


def show(rows):
    for route,fmt in sorted({(x['route'],x['format']) for x in rows}):
        group=[x for x in rows if (x['route'],x['format'])==(route,fmt)]
        for label in group[0]['cases']:
            for k in ('16','32','64'):
                samples=[x['cases'][label]['decisions'][k] for x in group]
                modes=('separate','joint_isotropic','head_4','head_16','head_4_bank','head_16_bank',
                       'full_covariance','true_reference_spectral')
                record=[sum(d['passed'][mode] for d in samples) for mode in modes]
                print(route,fmt,label,k,sum(d['actual'] for d in samples),record,
                      sum(d['isotropic_attains_separate'] for d in samples),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    checks=controls()
    schedules_checked=service_controls()
    rows=list(chain(gemm_results(measure,formats=FORMATS),wan_results(measure)))
    assert len(rows)==240
    show(rows)
    service=service_grid(rows)
    print(f"Compared {len(service)} paced resident-operand schedules.",flush=True)
    args.output.resolve().relative_to(ROOT/'results')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'report.json.gz').write_bytes(gzip.compress(
        json.dumps(dict(records=rows,controls=checks,service_controls=schedules_checked,service=service),allow_nan=False).encode(),mtime=0))
    print(f'Checked {checks} enclosure controls and {len(rows)} frozen input/format pairs.',flush=True)


if __name__=='__main__':
    main()
