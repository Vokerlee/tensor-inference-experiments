"""PRIVATE source opportunity: exact q-row differences, not re-quantized deltas."""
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
from experiment_evidence import source_provenance,save_report
from numpy_archive_prefix import read_prefix

root=Path.cwd();torch.set_num_threads(2)
parent_path=root/'reports/statistics/2026-12-08-activation-precision-headroom/results/activation-precision-headroom-private-20261208/report.json.gz'
parent=json.loads(gzip.decompress(parent_path.read_bytes()));assert parent['status']=='complete'
modules=sorted({Path(m.__file__).name for m in tuple(sys.modules.values()) if getattr(m,'__file__',None) and Path(m.__file__).resolve().parent==root/'scripts'})
out=root/'results/encoded-row-delta-gate-private-20261208';out.mkdir(exist_ok=False)
report=dict(status='running',**source_provenance(root,modules),prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),parent_sha256=digest(parent_path),families=[],limitations=[
    'PRIVATE first16 rows of three saved packing-eligible operators/30complex families. Source-only exact integer-code deltas on SAME original A8 row grids, no weights or receiving products. No new model/capture/output array archive.',
    'Differential activation processing already hardware prior (Diffy/DSTAR). No novelty claim. Here delta=q_r-q_prev, NOT quantization of physical x_r-x_prev. Row scales may differ: each output uses current alpha_r on current reconstructed unscaled integer dot, not the previously scaled output.',
    'ONE ordinary dot per row: RAW8 anchor or exact delta4/6 if its complete range fits; RAW8 otherwise. Proposed receiver keeps unscaled INT32/FP32 raw result and adds delta dot, then applies current scales/old typed stores. No extra online GEMM. This is only an unimplemented contract; no native row-prefix arithmetic or finite service proof.',
    'K<=256 symmetric A8/W8 ordinary products <=256*127**2<2**24; accepted delta<=127. Synthetic argument only: both old/current raw integer dots and their required difference fit exact FP32. Analog backend exactness is NOT assumed.',
    'Reset predictor at16-row episode, firstrow RAW. Preserve one shared source delta across ALL N/component consumers. Per-row mode2bits pooled; body32B aligned; unchanged scale metadata omitted from both. Physical256B transfers do NOT shrink automatically.',
    'Static packet cost excludes delta6 onK64. Observer adds K subtractions/range comparisons per subsequent row and K-byte previous-code state. Each delta row needs one128-lane raw-output addition plus512B unscaled prefix state per physical component/output-panel context; capacity/ports/initialization and FIFO/scale order remain unpriced.',
    'No changed-task quality or numerical guarantee for a complete deployed pipeline. If this source opportunity is weak, do not implement a serial prefix service or call the old differential-computation idea new.',
])
save_report(out/'report.json',report)
totals=Counter()
for original in parent['operators']:
    if not original['selected_orbits']:continue
    path=root/original['source_arrays'];assert digest(path)==original['source_arrays_sha256']
    patches,prefix=read_prefix(path,'patches',16)
    maps=scheme();source=(maps.input@torch.from_numpy(patches).to(torch.complex64)@maps.input.t()).permute(2,3,0,1).contiguous().numpy()
    for first,i,j in original['selected_orbits']:
        forms,steps,_=_encode(source[i,j,:,first:first+256],'sum-aware',False,sign=-1)
        q=np.concatenate(forms[:2],axis=1).astype(np.int16)
        k=q.shape[1];delta=q[1:]-q[:-1]
        maximum=np.abs(delta).max(axis=1)
        rows=[];count=Counter(source_rows=len(q),raw_source_bytes=q.size,mode_bytes=(2*len(q)+7)//8)
        panels=2*((original['cases']['current8']['output']['shape'][1]+127)//128)
        for r in range(len(q)):
            bits=8;is_delta=False;peak=None if r==0 else int(maximum[r-1])
            if r:
                for candidate in (4,6):
                    body=((k*candidate+7)//8+31)//32*32
                    if peak<=(1<<(candidate-1))-1 and body<k:
                        bits=candidate;is_delta=True;break
            size=((k*bits+7)//8+31)//32*32
            count['body_bytes']+=size
            count['delta_rows']+=int(is_delta)
            count['delta4_rows']+=int(is_delta and bits==4);count['delta6_rows']+=int(is_delta and bits==6)
            count['raw_rows']+=int(not is_delta)
            count['raw_prefix_vector_additions']+=panels*int(is_delta)
            rows.append(dict(row=r,delta_max_abs=peak,mode=('delta' if is_delta else 'raw')+str(bits)))
        count['source_bytes_saved']=count['raw_source_bytes']-count['body_bytes']-count['mode_bytes']
        family=dict(capture=original['capture'],layer=original['layer'],channel_start=first,coordinate=[i,j],width=k,rows=rows,counts=dict(count),delta_max_histogram=np.bincount(maximum,minlength=255).tolist(),source_arrays=original['source_arrays'],source_arrays_sha256=original['source_arrays_sha256'])
        report['families'].append(family);totals.update(count)
    save_report(out/'report.json',report);print('ENCODED_DELTA_OPERATOR',original['layer'],flush=True)
    del source,patches
assert len(report['families'])==30
report.update(status='complete',totals=dict(totals));save_report(out/'report.json',report)
print('ENCODED_DELTA_TOTAL',report['totals'],flush=True)
