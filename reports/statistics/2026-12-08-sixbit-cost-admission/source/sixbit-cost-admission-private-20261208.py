"""PRIVATE cost admission: never choose A6 when32B body alignment saves no bytes."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from array_evidence_audit import digest
from experiment_evidence import save_report
root=Path.cwd()
path=root/'results/sixbit-pooled-probe-private-20261208/report.json'
old=json.loads(path.read_text());assert old['status']=='complete'
out=root/'results/sixbit-cost-admission-private-20261208';out.mkdir(exist_ok=False)
rows=[]
for tol in (.01,.02,.05,.1):
    for probe in ('perfect','max4','max8','max16','pooled4','pooled8','pooled16'):
        for cadence in ((1,) if probe=='perfect' else (1,4,8)):
            count=Counter()
            for f in old['families']:
                body=((f['k']*6+7)//8+31)//32*32
                admissible=body+2<f['k']
                # Exclude statically ineligible families entirely from mode sidecars and probing.
                if admissible:count['mode_bytes']+=2
                last=None
                for row in f['rows']:
                    true=row['relative_l2'];current=row['row']%cadence==0
                    if probe=='perfect':chosen=true is not None and true<=tol
                    else:
                        sample=row['max_consumer_sample_relative_l2'][probe]
                        chosen=(sample is not None and sample<=tol) if cadence==1 else (not current and last is not None and last<=tol)
                        if current:last=sample
                    chosen=chosen and admissible
                    count['source_rows']+=1
                    count['statically_eligible_rows']+=int(admissible)
                    count['scheduled_probe_rows']+=int(admissible and current and probe!='perfect')
                    count['low6_source_rows']+=int(chosen)
                    count['false_accepts']+=int(chosen and (true is None or true>tol))
                    count['raw_source_bytes']+=f['k']
                    count['body_bytes']+=body if chosen else f['k']
                    count['sum_bytes']+=2*int(chosen)
                    count['correction_vector_operations']+=2*f['consumer_panels']*int(chosen)
                    count['uncached_prepared_coefficient_bytes']+=512*f['consumer_panels']*int(chosen)
            count['source_bytes_saved']=count['raw_source_bytes']-count['body_bytes']-count['mode_bytes']-count['sum_bytes']
            rows.append(dict(tolerance=tol,probe=probe,cadence=cadence,counts=dict(count),nondeployable_oracle_or_everyrow_probe=cadence==1))
report=dict(status='complete',experiments=old['experiments'],source_sha256=old['source_sha256'],prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),parent_sha256=digest(path),rows=rows,limitations=[
    'Metadata-only stronger static cost admission, not a new controller. After32B body alignment and2B integer sum, only K256 source rows are eligible; K64 uses A8, with no additional mode bits or probes in those static families.',
    'Same-row and perfect controls remain nondeployable input-bandwidth projections. Cadence4/8 use previous scheduled probes; omitted remainder error refers only to encoded A8 products, not final quality.',
    'Prepared coefficient retention, observer/correction/control/sidecar ports and physical transfers remain unpriced. No chip energy/speed or novelty claim.',
])
save_report(out/'report.json',report)
for case in rows:
    if case['tolerance']==.05 and case['probe'] in ('perfect','pooled4','pooled16'):print('SIXBIT_COST_ADMISSION',case,flush=True)
