"""PRIVATE A6 + centered two-bit remainder; same fixed A8/W8 grids."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from array_evidence_audit import digest
from coherent46_receiver import _encode, prepare
from complex_winograd import scheme
from experiment_evidence import source_provenance, save_report
from frozen_spatial_inputs import operators
from numpy_archive_prefix import read_prefix

root=Path.cwd()
torch.set_num_threads(2)
parent=root/'reports/statistics/2026-12-08-activation-precision-headroom/results/activation-precision-headroom-private-20261208/report.json.gz'
selected={(o['capture'],o['layer']) for o in json.loads(gzip.decompress(parent.read_bytes()))['operators'] if o['selected_orbits']}
modules=sorted({Path(m.__file__).name for m in tuple(sys.modules.values()) if getattr(m,'__file__',None) and Path(m.__file__).resolve().parent==root/'scripts'})
out=root/'results/sixbit-pooled-probe-private-20261208'
out.mkdir(exist_ok=False)
report=dict(status='running',**source_provenance(root,modules),prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),parent_sha256=digest(parent),families=[],limitations=[
    'PRIVATE first16 source rows of three saved packing-eligible operators. Standard q=4*h+low2 split and mean-residual correction, not new algebra or a deployed precision selector.',
    'Full A8 and low-bit receiving products are OFFLINE diagnostics; proposed scheduled A8 probe rows expose already computed low2 partials through NEW integer PE accumulators. No additional online receiving GEMM allowed; existing FP8 array does not provide this mode.',
    'ONE source decision across BOTH components and ALL N panels. Same-row sampled decisions are only an information diagnostic, not realized input-bandwidth savings. Cadence4/8 use only preceding probe state.',
    'Store exact unsigned sum(low2) in2B, recover mean with known K64/256. No FP16 mean approximation. Charge one shared source reduction, prepared column sums and two128-lane correction operations per consuming panel; no exact floating-point epilogue implemented.',
    'Optimistic packed mode bitmap and2B integer sum sidecar,32B aligned6bit body; original scale metadata common to both excluded. Sidecar banks/ports/control and physical256B transfers remain unimplemented/unpriced.',
    'Scores compare MAX per-consumer ratios versus pooled sampled numerator/denominator over all consumers; fixed leading4/8/16 columns need that many partial accumulators. Error is measured against encoded A8 products before inverse; not whole-network/task quality, energy, latency or novelty.',
])
save_report(out/'report.json',report)
for identity,data,weight,bias in operators(root,root/'results/spatial-winograd-digits-20261205/report.json'):
    if (identity['capture'],identity['layer']) not in selected: continue
    prepared=prepare(weight,bias,sign=-1,weight_guard='sum-aware',product_layout='packed-components-v1')
    patches,prefix=read_prefix(root/identity['source_arrays'],'patches',16)
    maps=scheme()
    source=(maps.input@torch.from_numpy(patches).to(torch.complex64)@maps.input.t()).permute(2,3,0,1).contiguous().numpy()
    for first,i,j in sorted(prepared.packed_orbits):
        forms,step,_=_encode(source[i,j,:,first:first+256],'sum-aware',False,sign=-1)
        q=np.concatenate(forms[:2],axis=1).astype(np.int64)
        k=q.shape[1]; high=q//4; low=q-4*high
        assert np.all((-32<=high)&(high<=31)&(0<=low)&(low<=3))
        low_sum=low.sum(axis=1)
        assert np.array_equal(low_sum.astype(np.uint16).astype(np.int64),low_sum)
        energies=np.zeros((16,2),dtype=np.float64)
        scores={str(p):np.zeros(16,dtype=np.float64) for p in (4,8,16)}
        pooled={str(p):np.zeros((16,2),dtype=np.float64) for p in (4,8,16)}
        consumers=0
        for panel in range(0,prepared.outputs,128):
            banks,scales=prepared.banks[first,panel,i,j]
            for w in banks:
                wi=w.astype(np.int64); consumers+=1
                full=q@wi.T; h=high@wi.T; l=low@wi.T
                assert np.array_equal(full,4*h+l)
                rem=l-low_sum[:,None]*wi.sum(axis=1)[None,:]/k
                den=(full*scales[None,:])**2; err=(rem*scales[None,:])**2
                energies[:,0]+=den.sum(axis=1); energies[:,1]+=err.sum(axis=1)
                for p in (4,8,16):
                    a,b=err[:,:p].sum(axis=1),den[:,:p].sum(axis=1)
                    pooled[str(p)][:,0]+=a
                    pooled[str(p)][:,1]+=b
                    ratios=np.sqrt(np.divide(a,b,out=np.full_like(a,np.inf),where=b>0))
                    ratios[(a==0)&(b==0)]=0
                    scores[str(p)]=np.maximum(scores[str(p)],ratios)
        pooled_scores={}
        for p,(a,b) in ((p,x.T) for p,x in pooled.items()):
            ratios=np.sqrt(np.divide(a,b,out=np.full_like(a,np.inf),where=b>0))
            ratios[(a==0)&(b==0)]=0
            pooled_scores['pooled'+p]=ratios
        scores={**{'max'+p:v for p,v in scores.items()},**pooled_scores}
        rows=[]
        for r in range(16):
            den,err=energies[r]
            rows.append(dict(row=r,reference_energy=float(den),error_energy=float(err),relative_l2=float(np.sqrt(err/den)) if den else (0.0 if not err else None),max_consumer_sample_relative_l2={p:float(v[r]) if np.isfinite(v[r]) else None for p,v in scores.items()}))
        report['families'].append(dict(**identity,channel_start=first,coordinate=[i,j],k=k,consumer_panels=consumers,rows=rows))
    save_report(out/'report.json',report)
    print('SIXBIT_PARTIAL_OPERATOR',identity['layer'],flush=True)
    del prepared,source,patches,weight,bias
assert len(report['families'])==30
report['summaries']=[]
for tol in (.01,.02,.05,.1):
    for probe in ('perfect','max4','max8','max16','pooled4','pooled8','pooled16'):
        for cadence in ((1,) if probe=='perfect' else (1,4,8)):
            count=Counter()
            for family in report['families']:
                last=None
                count['mode_bytes']+=2
                for row in family['rows']:
                    true=row['relative_l2']; current=row['row']%cadence==0
                    if probe=='perfect': chosen=true is not None and true<=tol
                    else:
                        sample=row['max_consumer_sample_relative_l2'][probe]
                        chosen=(sample is not None and sample<=tol) if cadence==1 else (not current and last is not None and last<=tol)
                        if current: last=sample
                    count['source_rows']+=1; count['low6_source_rows']+=int(chosen)
                    count['false_accepts']+=int(chosen and (true is None or true>tol))
                    count['admissible_rows']+=int(true is not None and true<=tol)
                    count['raw_source_bytes']+=family['k']
                    body=(family['k']*6+7)//8 if chosen else family['k']
                    count['body_bytes']+=((body+31)//32)*32
                    count['low_sum_bytes']+=2*int(chosen)
                    count['correction_vector_operations']+=2*family['consumer_panels']*int(chosen)
                    count['uncached_prepared_coefficient_bytes']+=512*family['consumer_panels']*int(chosen)
            count['source_bytes_saved']=count['raw_source_bytes']-count['body_bytes']-count['mode_bytes']-count['low_sum_bytes']
            report['summaries'].append(dict(tolerance=tol,probe=probe,cadence=cadence,counts=dict(count),nondeployable_oracle_or_everyrow_probe=cadence==1))
report['status']='complete'
save_report(out/'report.json',report)
for case in report['summaries']:
    if case['tolerance'] in (.02,.05) and case['probe'] in ('perfect','pooled4','pooled16'): print('SIXBIT_PARTIAL_GATE',case,flush=True)
