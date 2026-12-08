"""PRIVATE strengthen exact delta control with a zero-delta no-product mode."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from array_evidence_audit import digest
from experiment_evidence import save_report
root=Path.cwd();path=root/'results/all-coordinate-delta-gate-private-20261208/report.json'
old=json.loads(path.read_text());assert old['status']=='complete'
out=root/'results/encoded-delta-zero-audit-private-20261208';out.mkdir(exist_ok=False)
total=Counter();families=[]
for operator in old['operators']:
    for f in operator['families']:
        count=Counter();rows=[]
        for row in f['rows']:
            zero_delta=row['row']>0 and row['raw_max_abs']>0 and row['delta_max_abs']==0
            mode='DELTA0' if zero_delta else row['selected_mode']
            previous_size=0 if row['selected_mode']=='ZERO' else ((f['width']*int(row['selected_mode'][-1])+7)//8+31)//32*32
            count['extra_zero_delta_rows']+=int(zero_delta)
            count['extra_body_bytes_saved']+=previous_size*int(zero_delta)
            rows.append(dict(row=row['row'],mode=mode))
        count['body_bytes_saved_vs_strong_raw']=f['counts']['incremental_body_bytes_saved']+count['extra_body_bytes_saved']
        count['total_bytes_saved_vs_strong_raw']=count['body_bytes_saved_vs_strong_raw']-f['counts']['delta_mode_bytes']+f['counts']['baseline_mode_bytes']
        families.append(dict(capture=operator['capture'],layer=operator['layer'],channel_start=f['channel_start'],coordinate=f['coordinate'],form=f['form'],width=f['width'],rows=rows,counts=dict(count)))
        total.update(count)
# An independent integer identity check with deliberately different per-row scales.
import numpy as np
rng=np.random.default_rng(20261208)
checks=0
for k in (32,64,128,256):
    q=rng.integers(-127,128,size=(16,k),dtype=np.int32)
    q[2]=q[1];q[4]=0;q[7]=q[6]
    w=rng.integers(-127,128,size=(k,17),dtype=np.int32)
    full=q.astype(np.int64)@w.astype(np.int64)
    prefix=full[0].astype(np.float32)
    for r in range(1,len(q)):
        delta=(q[r]-q[r-1]).astype(np.int64)
        d=delta@w.astype(np.int64)
        prefix=prefix+d.astype(np.float32)
        assert np.array_equal(prefix.astype(np.int64),full[r])
        alpha=np.float32(2.**((r%9)-4));old_alpha=np.float32(2.**(((r-1)%9)-4))
        assert np.array_equal(prefix*alpha,full[r].astype(np.float32)*alpha)
        checks+=1
report=dict(status='complete',experiments=old['experiments'],source_sha256=old['source_sha256'],prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),parent_sha256=digest(path),families=families,totals=dict(total),synthetic_prefix_scale_checks=checks,limitations=[
    'Metadata-only addition of DELTA0, no code/body/product when current q equals previous q. Seven modes still fit3bits; ZERO currentq rows alreadyfree inbaseline and not counted as new zero-delta wins.',
    'Synthetic integer/F32 prefix check is OFFLINE validation only, with distinct current scale at every row; not a native receiver or end-to-end typed-state proof. Synthetic fullrange9bit deltas also fit exactFP32 bounds, but are not proposed as8bit hardware operands.',
    'No receiving model weights or new model/capture/output archives. Incomplete hardware traffic/cost model; source capacity/counts only.',
])
save_report(out/'report.json',report);print('DELTA_ZERO_AUDIT',report['totals'],checks,flush=True)
