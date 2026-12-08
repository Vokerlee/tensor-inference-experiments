"""PRIVATE source-only bounded-error rounding versus lossless bus inversion."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from array_evidence_audit import digest
from coherent46_receiver import _encode
from complex_winograd import scheme
from experiment_evidence import source_provenance, save_report
from numpy_archive_prefix import read_prefix

root=Path.cwd();torch.set_num_threads(2)
parent_path=root/'reports/statistics/2026-12-08-activation-precision-headroom/results/activation-precision-headroom-private-20261208/report.json.gz'
parent=json.loads(gzip.decompress(parent_path.read_bytes()));assert parent['status']=='complete'
modules=sorted({Path(m.__file__).name for m in tuple(sys.modules.values()) if getattr(m,'__file__',None) and Path(m.__file__).resolve().parent==root/'scripts'})
out=root/'results/switching-rounding-source-v2-private-20261208';out.mkdir(exist_ok=False)
report=dict(status='running',**source_provenance(root,modules),prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),parent_sha256=digest(parent_path),families=[],limitations=[
    'PRIVATE first16 saved regions of three packing-eligible operators/30complex families. Source-only screen; no weights or receiving products. No new model/capture/output array archive. Not whole-model quality.',
    'Reuse original coherent A8 guard/scales and shared two-component source. RNE zero codes are preserved. Other adjacent levels must have normalized absolute error <= declared cap .625/.75/1. This is a known bounded-distortion/low-switching coding principle, not established novelty.',
    'Sequential physical source-row episode length16, reset previous decoded and encoded bytes/flags tozero at each family. First row fixed RNE. Actual whole-decoder issue order, cross-context continuity/banking and scale/header traffic are NOT implemented.',
    'Compare ordinary RNE, raw-Hamming-greedy neighboring codes, and joint neighboring-code/group-inversion selection. Bus inversion is LOSSLESS with one flag per8/32/128data bits, counts data AND flag transitions; decode check is exact. Decoded PE-input transitions are measured separately.',
    'Bus inversion needs proposed encoder/decoder/flag ports. Per-group inverse selection uses a shared flag; group output ties prefer no inversion, per-value ties prefer original RNE. Joint search shares two popcounts per scalar across both inverse hypotheses, not a full matrix product.',
    'Final v2 source SSE uses FP64 q*step reconstruction; preliminary v1 rounded that multiplication to FP32. Work separates raw-rounding state from additional bus encoder state/popcounts; these are upper-bound action inventories, not a physical circuit. No payload, operation-count or precision-width reduction. Whole-energy bounds are conditional: affected-edge baseline energy share times its measured transition reduction, BEFORE positive controller/metadata/decode costs. No measured area, clock, power or energy; internal multiplier/accumulator activity is not modeled.',
    'Local source SSE and error caps do not bound receiving-output or task errors; cross-row quantization bias and controller propagation remain untested. Fallback three-form coherence is not touched or claimed supported.',
])
save_report(out/'report.json',report)
pop=np.array([i.bit_count() for i in range(256)],dtype=np.uint8)

def byte(q):return (q.astype(np.int16)&255).astype(np.uint8)

def hd(a,b):return pop[np.bitwise_xor(a,b)].astype(np.int32)

def invert_encode(q,group_bytes):
    last=np.zeros(q.shape[1],dtype=np.uint8)
    flag=np.zeros(q.shape[1]//group_bytes,dtype=np.int8)
    data_changes=flag_changes=0
    for row in q:
        raw=byte(row).reshape(-1,group_bytes)
        distances=hd(raw,last.reshape(-1,group_bytes)).sum(axis=1)
        choose=(8*group_bytes-distances+1-flag)<(distances+flag)
        encoded=np.bitwise_xor(raw,np.where(choose[:,None],255,0).astype(np.uint8))
        assert np.array_equal(np.bitwise_xor(encoded,np.where(choose[:,None],255,0).astype(np.uint8)),raw)
        data_changes+=int(hd(encoded,last.reshape(-1,group_bytes)).sum())
        flag_changes+=int(np.count_nonzero(choose!=flag))
        last=encoded.ravel();flag=choose.astype(np.int8)
    return dict(data_transitions=data_changes,flag_transitions=flag_changes,total_transitions=data_changes+flag_changes,flag_values=q.shape[0]*q.shape[1]//group_bytes)

def candidates(normalized,nearest,cap):
    low=np.floor(normalized).astype(np.int16)
    other=np.where(nearest==low,np.ceil(normalized),low).astype(np.int16)
    allowed=(nearest!=0)&(other>=-127)&(other<=127)&(np.abs(normalized-other)<=cap)
    return np.where(allowed,other,nearest).astype(np.int16),allowed

def select(normalized,nearest,cap,group_bytes,joint):
    result=nearest.astype(np.int16).copy();other,allowed=candidates(normalized,nearest,cap)
    prev_dec=np.zeros(nearest.shape[1],np.uint8)
    prev_enc=prev_dec.copy();prev_flag=np.zeros(nearest.shape[1]//group_bytes,np.int8)
    for r in range(len(nearest)):
        current,alternative=byte(nearest[r]),byte(other[r])
        if r==0:
            chosen=current.copy()
        elif not joint:
            choose=hd(alternative,prev_dec)<hd(current,prev_dec)
            result[r]=np.where(choose,other[r],nearest[r]);chosen=byte(result[r])
        else:
            a=hd(current,prev_enc);b=hd(alternative,prev_enc)
            choose0=b<a;choose1=b>a
            costs0=np.minimum(a,b).reshape(-1,group_bytes).sum(axis=1)+prev_flag
            costs1=(8-np.maximum(a,b)).reshape(-1,group_bytes).sum(axis=1)+1-prev_flag
            flip=costs1<costs0
            choose=np.where(np.repeat(flip,group_bytes),choose1,choose0)
            result[r]=np.where(choose,other[r],nearest[r]);chosen=byte(result[r])
        # Update the physical bus-invert state even for raw-directed rounding.
        distance=hd(chosen,prev_enc).reshape(-1,group_bytes).sum(axis=1)
        flip=(8*group_bytes-distance+1-prev_flag)<(distance+prev_flag)
        prev_enc=np.bitwise_xor(chosen,np.repeat(flip.astype(np.uint8)*255,group_bytes))
        prev_flag=flip.astype(np.int8);prev_dec=chosen
    assert np.all(result[nearest==0]==0)
    assert np.all(np.abs(normalized-result)<=cap+1e-6)
    return result,int(allowed.sum())

def metrics(q,nearest,values,steps,group_bytes):
    decoded=byte(q);previous=np.vstack((np.zeros((1,q.shape[1]),np.uint8),decoded[:-1]))
    error=q.astype(np.float64)*steps[:,None]-values
    return dict(source_sse=float(np.square(error).sum()),source_error_mean=float(error.mean()),source_error_max_abs=float(np.abs(error).max()),max_error_in_steps=float(np.abs(q-values/steps[:,None]).max()),changed_codes=int(np.count_nonzero(q!=nearest)),decoded_transitions=int(hd(decoded,previous).sum()),same_previous_values=int(np.count_nonzero(decoded==previous)),rne_zero_codes=int(np.count_nonzero(nearest==0)),code_values=q.size,bus_invert=invert_encode(q,group_bytes))

for original in parent['operators']:
    if not original['selected_orbits']:continue
    path=root/original['source_arrays'];assert digest(path)==original['source_arrays_sha256']
    patches,prefix=read_prefix(path,'patches',16)
    maps=scheme();source=(maps.input@torch.from_numpy(patches).to(torch.complex64)@maps.input.t()).permute(2,3,0,1).contiguous().numpy()
    for first,i,j in original['selected_orbits']:
        values=source[i,j,:,first:first+256]
        forms,steps,_=_encode(values,'sum-aware',False,sign=-1)
        nearest=np.concatenate(forms[:2],axis=1).astype(np.int16)
        exact=np.concatenate((values.real,values.imag),axis=1).astype(np.float64)
        normalized=exact/steps[:,None]
        assert nearest.shape[1] in (64,256)
        family=dict(capture=original['capture'],layer=original['layer'],channel_start=first,coordinate=[i,j],width=nearest.shape[1],rows=len(nearest),source_arrays=original['source_arrays'],source_arrays_sha256=original['source_arrays_sha256'],prefix=prefix,policies=[])
        for size in (1,4,16):
            family['policies'].append(dict(method='rne',cap=.5,group_bits=size*8,metrics=metrics(nearest,nearest,exact,steps,size)))
            for cap in (.625,.75,1.):
                for joint in (False,True):
                    codes,eligible=select(normalized,nearest,cap,size,joint)
                    family['policies'].append(dict(method='joint-invert-rounding' if joint else 'raw-hamming-rounding',cap=cap,group_bits=size*8,eligible_adjacent_codes=eligible,metrics=metrics(codes,nearest,exact,steps,size),work=dict(candidate_popcount8_upper_bound=2*codes.size,additional_bus_encoder_popcount8_upper_bound=0 if joint else codes.size,scalar_candidate_comparisons_upper_bound=2*codes.size if joint else codes.size,group_mode_comparisons_upper_bound=len(codes)*codes.shape[1]//size,previous_decoded_bytes=0 if joint else codes.shape[1],previous_encoded_bytes=codes.shape[1],previous_invert_flag_bits=codes.shape[1]//size,first_row_held_rne=True)))
        report['families'].append(family)
    save_report(out/'report.json',report);print('SWITCHING_SOURCE_OPERATOR',original['layer'],flush=True)
    del patches,source
assert len(report['families'])==30
sums={}
for f in report['families']:
    for p in f['policies']:
        key=f"{p['method']}:cap{p['cap']}:g{p['group_bits']}"
        c=sums.setdefault(key,Counter());m=p['metrics']
        c.update({k:m[k] for k in ('source_sse','changed_codes','decoded_transitions','same_previous_values','rne_zero_codes','code_values')})
        c.update({'bus_'+k:v for k,v in m['bus_invert'].items()})
report['totals']={k:dict(v) for k,v in sums.items()}
report['conditional_wire_bounds']=[]
for key,value in report['totals'].items():
    size=key.rsplit(':g',1)[1];base=report['totals']['rne:cap0.5:g'+size]
    reduction=1-value['bus_total_transitions']/base['bus_total_transitions']
    report['conditional_wire_bounds'].append(dict(policy=key,reduction_vs_lossless_rne_businvert=reduction,affected_energy_share_needed_for10percent_before_overhead=.1/reduction if reduction>0 else None,bounds_before_overhead={str(f):f*reduction for f in (.02,.1,.25,.5,1.)}))
report['status']='complete';save_report(out/'report.json',report)
for key,m in report['totals'].items():
    if ':g32' in key:print('SWITCHING_SOURCE_TOTAL',key,m,flush=True)
