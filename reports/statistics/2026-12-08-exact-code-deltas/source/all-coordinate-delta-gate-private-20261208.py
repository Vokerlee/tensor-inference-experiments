"""PRIVATE all-coordinate exact-delta gate versus strong raw range packing."""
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
from complex_winograd import ORBITS,scheme
from experiment_evidence import source_provenance,save_report
from numpy_archive_prefix import read_prefix

root=Path.cwd();torch.set_num_threads(2)
parent_path=root/'reports/statistics/2026-12-08-activation-precision-headroom/results/activation-precision-headroom-private-20261208/report.json.gz'
parent=json.loads(gzip.decompress(parent_path.read_bytes()));assert parent['status']=='complete'
modules=sorted({Path(m.__file__).name for m in tuple(sys.modules.values()) if getattr(m,'__file__',None) and Path(m.__file__).resolve().parent==root/'scripts'})
out=root/'results/all-coordinate-delta-gate-private-20261208';out.mkdir(exist_ok=False)
report=dict(status='running',**source_provenance(root,modules),prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),parent_sha256=digest(parent_path),operators=[],limitations=[
    'PRIVATE first16 rows of all12 saved geometries, ALLreal/complex orbits/K groups, retaining original coherentA8 sourcegrids and selectedpacked layout. More complete source-only screen, not new independent media, task quality or physical traffic.',
    'Known differential computation prior: Diffy/DSTAR. Delta=q_current-q_previous in INTEGERCODE space, not re-quantized original-value differences. Distinct alpha scales are handled only by applying CURRENT alpha after recovering unscaled current rawdot; previous scaled outputs are invalid prefixes.',
    'Strong control chooses ZERO/RAW4/RAW6/RAW8 from whole current-vector ranges,2bitmode. Delta candidate uses same strong RAW modes plus DELTA4/DELTA6,3bitmode; select delta ONLY if its32B-aligned body strictly improves strongest RAW body. No uselesssamewidth delta. ZERO resets prefix, no new multiplication.',
    'Source-only projections: shared source acrossALLN, independent physical code forms, no model weights or receiving products. Prepared zero-W contexts may remove consumers; no actual prefix counts or physical issue/energy claims. Shape-only N-panel count is not actual service.',
    'All modes decode to SAMEoriginalq; an UNIMPLEMENTED receiver could execute one ordinary RAW/delta product and exact unscaled raw-prefix addition. Per-row finiteFP32 prefix arithmetic, scales, typedK/inverse accumulation, leases/ports/flags and actualschedule require separate proof. No extra online GEMM.',
    'PrevioussourcecodeKbytes, up to512B prefix perphysicalweightcontext, vectoraddperdeltareturn and observer Ksubtractions/range reductions are additional. Fixed256Binput/128FP32out remainunchanged; packing reducescapacityonlyunless actualcoalesceddelivery is implemented.',
    'Existing zero rows excluded fromcompactRAW payload; per-family mode bytes are explicit overhead, oldcommon scale/header metadata omitted. Broadercalibrated approximate/time-step delta methods are not rejected by failure of this fixed exact-code route.',
])
save_report(out/'report.json',report)
totals=Counter()
def body(width,bits):return ((width*bits+7)//8+31)//32*32
for original in parent['operators']:
    path=root/original['source_arrays'];assert digest(path)==original['source_arrays_sha256']
    patches,prefix=read_prefix(path,'patches',16)
    maps=scheme();source=(maps.input@torch.from_numpy(patches).to(torch.complex64)@maps.input.t()).permute(2,3,0,1).contiguous().numpy()
    selected={tuple(key) for key in original['selected_orbits']}
    operator=dict(capture=original['capture'],layer=original['layer'],source_arrays=original['source_arrays'],source_arrays_sha256=original['source_arrays_sha256'],prefix=prefix,families=[])
    for first in range(0,source.shape[-1],256):
        for i,j,pair in ORBITS:
            real=pair==(i,j)
            forms,steps,_=_encode(source[i,j,:,first:first+256],'sum-aware',real,sign=-1)
            physical=(np.concatenate(forms[:2],axis=1),) if (first,i,j) in selected else forms
            for form,q8 in enumerate(physical):
                q=q8.astype(np.int16);width=q.shape[1]
                maxima=np.abs(q).max(axis=1);delta=q[1:]-q[:-1];dm=np.abs(delta).max(axis=1)
                count=Counter(source_rows=len(q),baseline_mode_bytes=(len(q)*2+7)//8,delta_mode_bytes=(len(q)*3+7)//8)
                rows=[]
                for r in range(len(q)):
                    maximum=int(maxima[r]);rawbits=next((b for b in (4,6,8) if maximum<=(1<<(b-1))-1),8)
                    rawsize=body(width,rawbits) if maximum else 0
                    bestsize=rawsize;chosen='ZERO' if not maximum else f'RAW{rawbits}'
                    if r and maximum:
                        for b in (4,6):
                            if dm[r-1]<=(1<<(b-1))-1 and body(width,b)<bestsize:
                                bestsize=body(width,b);chosen=f'DELTA{b}'
                    count['compact_raw8_bytes']+=width*int(maximum>0)
                    count['strong_raw_body_bytes']+=rawsize
                    count['delta_body_bytes']+=bestsize
                    count['zero_rows']+=int(maximum==0)
                    count['selected_delta_rows']+=int(chosen.startswith('DELTA'))
                    count['raw4_rows']+=int(maximum>0 and rawbits==4)
                    count['raw6_rows']+=int(maximum>0 and rawbits==6)
                    rows.append(dict(row=r,raw_max_abs=maximum,delta_max_abs=None if r==0 else int(dm[r-1]),strong_raw_mode='ZERO' if not maximum else f'RAW{rawbits}',selected_mode=chosen))
                count['incremental_body_bytes_saved']=count['strong_raw_body_bytes']-count['delta_body_bytes']
                count['incremental_total_bytes_saved']=count['incremental_body_bytes_saved']-count['delta_mode_bytes']+count['baseline_mode_bytes']
                operator['families'].append(dict(channel_start=first,coordinate=[i,j],real=real,packed=(first,i,j) in selected,form=form,width=width,rows=rows,delta_max_histogram=np.bincount(dm,minlength=255).tolist(),counts=dict(count)))
                totals.update(count)
    report['operators'].append(operator);save_report(out/'report.json',report)
    print('ALL_COORDINATE_DELTA_OPERATOR',original['layer'],len(operator['families']),flush=True)
    del patches,source
assert len(report['operators'])==12
report.update(status='complete',totals=dict(totals));save_report(out/'report.json',report)
print('ALL_COORDINATE_DELTA_TOTAL',report['totals'],flush=True)
