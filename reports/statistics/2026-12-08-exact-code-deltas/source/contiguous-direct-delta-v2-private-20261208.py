"""PRIVATE local raster-neighbor test, using windows inside existing6x6 patches."""
from collections import Counter
import gzip,hashlib,json
from pathlib import Path
import sys
import numpy as np
import torch
from array_evidence_audit import digest
from experiment_evidence import source_provenance,save_report
from numpy_archive_prefix import read_prefix
from one_sided_post_precision import encode_limit

root=Path.cwd();torch.set_num_threads(2)
p=root/'reports/statistics/2026-12-08-activation-precision-headroom/results/activation-precision-headroom-private-20261208/report.json.gz'
parent=json.loads(gzip.decompress(p.read_bytes()));assert parent['status']=='complete'
modules=sorted({Path(m.__file__).name for m in tuple(sys.modules.values()) if getattr(m,'__file__',None) and Path(m.__file__).resolve().parent==root/'scripts'})
out=root/'results/contiguous-direct-delta-v2-private-20261208';out.mkdir(exist_ok=False)
report=dict(status='running',**source_provenance(root,modules),prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),parent_sha256=digest(p),operators=[],limitations=[
    'PRIVATE first4 saved6x6 patches per12geometries; each supplies16TRUEadjacent raster-order3x3 outputwindows (4x4), not widely spaced F4capture rows. No new source or model execution/capture/weights/output tensor archives.',
    'Direct-im2col NEWCONTROL, not same F4 encoded operator. Per-current-row/K256 containingFP32 scale andRNE signedA8codes, no activation calibration. Exact code deltas target THATencoded direct operator only. No receiving products or task quality tested.',
    'AllKchunks share source acrossALLN. Finalv2 baseline adds exactsame/opposite previous-code reuse toZERO/RAW4/6/8 (sixmodes/3bits); delta addsDELTA4/6 (eightmodes/3bits). REPEAT+/REPEAT- are alreadyfreebody inbaseline and notnewdelta wins. Signedzero/prefix arithmetic is not implemented. Choose delta only if its32B-aligned body strictly improves strongest rawbody. Firstrowanchor; each patch/K group resetsstate.',
    'Input arrays originally come from evenly sampled F4tiles. Their selected_indices are retained to expose why an ordered sample does NOT establish neighboring tiles. The present local raster gives true adjacent windows but no long trajectory, rowbuffer or wholeframe issue schedule.',
    'Previouscode/prefix storage, vectoradd, quantizer/observer/routing/ports/flags and physical fixed256Binput/512Boutput remain paid/unknown. No cycles/energy claim. Im2col operand capacity is not unique-source-pixel memory saving.',
    'Differential computation is established Diffy/DSTAR prior. No newalgorithm/novelty claim; this tests representation and locality. A native finite receiver with varyingcurrent scales and unchangedK/inverse/store order still needs proof ifopportunitywarrants.',
])
save_report(out/'report.json',report)
totals=Counter()
def body(width,bits):return ((width*bits+7)//8+31)//32*32
for original in parent['operators']:
    path=root/original['source_arrays'];assert digest(path)==original['source_arrays_sha256']
    patches,prefix=read_prefix(path,'patches',4)
    indices,index_meta=read_prefix(path,'selected_indices',16)
    assert patches.shape[-2:]==(6,6) and indices.ndim==1
    operator=dict(capture=original['capture'],layer=original['layer'],source_arrays=original['source_arrays'],source_arrays_sha256=original['source_arrays_sha256'],prefix=prefix,original_sampled_tile_indices=indices.tolist(),families=[],unfold_indexing_exact=False)
    for number,patch in enumerate(patches):
        rows=np.stack([patch[:,y:y+3,x:x+3].transpose(1,2,0).reshape(-1) for y in range(4) for x in range(4)])
        if number==0:
            reference=torch.nn.functional.unfold(torch.from_numpy(patch[None]),(3,3)).reshape(1,patch.shape[0],9,16).permute(0,3,2,1).reshape(16,-1).numpy()
            assert np.array_equal(rows,reference);operator['unfold_indexing_exact']=True
        for first in range(0,rows.shape[1],256):
            q=encode_limit(rows[:,first:first+256],127).codes.astype(np.int16)
            width=q.shape[1];peaks=np.abs(q).max(axis=1);dm=np.abs(q[1:]-q[:-1]).max(axis=1)
            c=Counter(source_rows=16,baseline_mode_bytes=6,delta_mode_bytes=6)
            modes=[]
            for r in range(16):
                maximum=int(peaks[r]);b=next((v for v in (4,6,8) if maximum<=(1<<(v-1))-1),8)
                original_size=body(width,b) if maximum else 0
                base_mode='ZERO' if not maximum else f'RAW{b}'
                if r and maximum and np.array_equal(q[r],q[r-1]):base_mode='REPEAT+';original_size=0
                elif r and maximum and np.array_equal(q[r],-q[r-1]):base_mode='REPEAT-';original_size=0
                size=original_size;mode=base_mode
                if r and maximum and not base_mode.startswith('REPEAT'):
                    if dm[r-1]==0:mode='DELTA0';size=0
                    else:
                        for v in (4,6):
                            if dm[r-1]<=(1<<(v-1))-1 and body(width,v)<size:size=body(width,v);mode=f'DELTA{v}'
                c['compact_raw8_bytes']+=width*int(maximum>0);c['strong_raw_body_bytes']+=original_size;c['delta_body_bytes']+=size
                c['repeat_rows']+=int(base_mode.startswith('REPEAT'));c['zero_rows']+=int(maximum==0);c['delta_rows']+=int(mode.startswith('DELTA'));c[mode+'_rows']+=1
                modes.append(dict(row=r,raster_position=[r//4,r%4],raw_max_abs=maximum,delta_max_abs=None if r==0 else int(dm[r-1]),baseline_mode=base_mode,mode=mode))
            c['incremental_body_bytes_saved']=c['strong_raw_body_bytes']-c['delta_body_bytes']
            c['incremental_total_bytes_saved']=c['incremental_body_bytes_saved']-c['delta_mode_bytes']+c['baseline_mode_bytes']
            operator['families'].append(dict(patch=number,k_start=first,width=width,rows=modes,counts=dict(c),delta_max_histogram=np.bincount(dm,minlength=255).tolist()))
            totals.update(c)
    report['operators'].append(operator);save_report(out/'report.json',report)
    print('CONTIGUOUS_DIRECT_OPERATOR',original['layer'],len(operator['families']),flush=True)
assert len(report['operators'])==12
report.update(status='complete',totals=dict(totals));save_report(out/'report.json',report)
print('CONTIGUOUS_DIRECT_TOTAL',report['totals'],flush=True)
