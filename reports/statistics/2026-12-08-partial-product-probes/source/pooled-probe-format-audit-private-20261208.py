"""PRIVATE optimistic pooled sidecar and perfect-selection comparison."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report

root=Path.cwd()
path=root/'results/shared-source-probe-audit-private-20261208/report.json'
old=json.loads(path.read_text()); assert old['status']=='complete'
out=root/'results/pooled-probe-format-audit-private-20261208'
out.mkdir(exist_ok=False)
rows=[]
for tolerance in (.01,.02,.05,.1):
    for probe in ('perfect-current-selection',*old['families'][0]['rows'][0]['max_consumer_sample_relative_l2']):
        for cadence in ((1,) if probe=='perfect-current-selection' else (1,4,8)):
            count=Counter()
            for family in old['families']:
                count['pooled_mode_bytes']+=(len(family['rows'])+7)//8
                last=None
                for row in family['rows']:
                    true=row['relative_l2']
                    if probe=='perfect-current-selection':
                        chosen=true is not None and true<=tolerance
                    else:
                        sample=row['max_consumer_sample_relative_l2'][probe]
                        current=row['row']%cadence==0
                        chosen=(sample is not None and sample<=tolerance) if cadence==1 else (not current and last is not None and last<=tolerance)
                        if current: last=sample
                    count['source_rows']+=1
                    count['low4_source_rows']+=int(chosen)
                    count['false_accepts']+=int(chosen and (true is None or true>tolerance))
                    count['raw_source_bytes']+=family['k']
                    # Sidecar separately packed, no artificial per-row tag alignment penalty.
                    body=(family['k']+1)//2 if chosen else family['k']
                    count['body_bytes']+=((body+31)//32)*32
                    count['residual_mean_bytes']+=2*int(chosen)
                    count['correction_vector_operations']+=2*family['consumer_panels']*int(chosen)
                    count['uncached_prepared_coefficient_bytes']+=512*family['consumer_panels']*int(chosen)
            count['projected_total_bytes']=count['body_bytes']+count['pooled_mode_bytes']+count['residual_mean_bytes']
            count['source_bytes_saved']=count['raw_source_bytes']-count['projected_total_bytes']
            rows.append(dict(tolerance=tolerance,probe=probe,cadence=cadence,counts=dict(count),nondeployable_oracle_or_everyrow_probe=cadence==1))
report=dict(status='complete',experiments=old['experiments'],source_sha256=old['source_sha256'],prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),parent_sha256=digest(path),rows=rows,limitations=[
    'Metadata-only stronger-format check: packed1bit mode and FP16 residual mean per selected source row use a separate perfectly pooled sidecar. Addresses/alignment/extra banks/decoder ports not priced: optimistic capacity, not hardware traffic.',
    'Perfect-current-selection uses actual full receiving error ONLY as an offline upper-opportunity baseline; NOT deployable without additional products. Same-row sampled cases require full A8 input for every row, so reported hypothetical lower-bit storage is not realized bandwidth.',
    'Cadence4/8 use previous scheduled full-A8 probes; all source consumers share one decision. Errors refer to encoded A8 products with known mean correction, not final task quality.',
    'Uncached coefficient bytes are a delivery count, not a miss claim:512B per physical consumer per use; resident coefficient option must pay retention/ports and all vector operations. No energy or physical throughput claim.',
])
save_report(out/'report.json',report)
for case in rows:
    if case['probe'] in ('first4','norm-quantile4','perfect-current-selection') and case['tolerance'] in (.05,.1): print('POOLED_PROBE_FORMAT',case,flush=True)
