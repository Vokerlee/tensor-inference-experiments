"""Summarize bound full-decoder observations and conditional service profiles."""
import json
from pathlib import Path
root=Path.cwd();runs=[];audits=[];arrivals=0
for suffix in ('128','256','256-condition1'):
    nn=json.loads((root/f'results/cpu-sana-refinement-service-{suffix}-20261207/report.json').read_text())
    service=json.loads((root/f'results/refinement-service-projection-{suffix}-20261207/report.json').read_text())
    audit=json.loads((root/f'results/cpu-sana-refinement-service-audit-{suffix}-20261207/report.json').read_text())
    assert nn['status']==service['status']==audit['status']=='complete'
    cases=[]
    for c in nn['cases']:
        steps=sum(l['work'].get('padded_vector_correction_steps',0) for l in c['layers'])
        work={k:sum(l['work'].get(k,0) for l in c['layers']) for k in ('rhs_row_read_bytes','actual_encoding_values','correction_vectors','padded_correction_components','source_header_logical_bytes','source_sparse_count_and_entry_bytes')}
        record=dict(mode=c['mode'],quality=c['quality'],issued_vectors=c['issued_vectors'],correction_steps=steps,mean_steps_per_array_vector=steps/c['issued_vectors'] if c['issued_vectors'] else None,work=work)
        if c['mode'].startswith('adaptive9-'):
            record['service_profiles']=next(s['profiles'] for s in service['cases'] if s['mode']==c['mode'])
            record['row_trace_container_bytes']=(root/f'results/cpu-sana-refinement-service-{suffix}-20261207'/c['row_trace']['arrays']).stat().st_size
            arrivals+=sum(s['result']['array_vectors'] for s in record['service_profiles'])
        cases.append(record)
    runs.append(dict(suffix=suffix,maximum_rss_kib=nn['maximum_rss_kib'],cases=cases,service_maximum_rss_kib=service['maximum_rss_kib']))
    audits.append({k:audit[k] for k in ('output_words_checked','logical_rows_checked','source_trace_rows_checked')})
print(json.dumps(dict(status='complete',runs=runs,audit_totals={k:sum(a[k] for a in audits) for k in audits[0]},conditional_profiles=84,projected_vector_arrivals=arrivals,limitations=['Same three reused cropped decoder inputs/resolutions; no unseen prompts, original-resolution task quality or energy.','Conditional service profiles synchronize LOW availability and correction launch; source-early correction and matrix latency are separate necessary controls.','Queue/inventory counts do not prove full ARG/RESULT/GENERAL fit, bank-port service or complete NPU latency.']),indent=2))
