"""Bind fresh quality to work and frozen same-source allocation diagnostics."""

import hashlib
import json
from pathlib import Path

import numpy as np

CENTRAL = Path(__file__).resolve().parents[2]
ROOT = CENTRAL / 'code/tensor-inference-experiments'
POLICIES = ('service-s8-half-b8','service-s8-half-b32','service-s8-one-b8','service-s8-one-b32')
WORK = ('issued_vectors','padded_vector_correction_steps','rhs_row_read_bytes',
        'sparse_correction_vectors','actual_encoding_values','current_range_values',
        'source_header_logical_bytes','source_sparse_count_and_entry_bytes')


def load(relative):
    p = ROOT / relative
    data = json.loads(p.read_text())
    assert data['status'] == 'complete'
    return data,dict(path=relative,sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def allocation(suffix):
    p = ROOT / f'results/refinement-admission-{suffix}-20261207/report.json'
    d = json.loads(p.read_text());total={mode:dict(cheap_rows=0,rejected_cheap_rows=0,
        selected_expensive_rows=0,selected_expensive_steps=0,selected_steps=0) for mode in POLICIES}
    layer_ids={name:i for i,name in enumerate(dict.fromkeys(b['layer'] for b in d['batches']))}
    with np.load(p.parent/d['arrays'],allow_pickle=False) as arrays:
        for b in d['batches']:
            prefix=f"layer{layer_ids[b['layer']]}_batch{b['batch']}"
            candidate=arrays[prefix+'_candidate'];cheap=(candidate>0)&(candidate<=4)
            expensive=(candidate>4)&(candidate<=8)
            for mode in POLICIES:
                selected=arrays[prefix+'_'+mode];chosen=selected>0
                t=total[mode];t['cheap_rows']+=int(cheap.sum())
                t['rejected_cheap_rows']+=int(np.sum(cheap&~chosen))
                t['selected_expensive_rows']+=int(np.sum(expensive&chosen))
                t['selected_expensive_steps']+=int(selected[expensive].sum())
                t['selected_steps']+=int(selected.sum())
    return dict(source=str(p.relative_to(ROOT)),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                units='Source rows/steps before four-panel repetition; frozen S8 trajectory only, not a causal explanation of fresh-network quality.',policies=total)


def summarize(suffix):
    data,identity=load(f'results/cpu-sana-service-{suffix}-20261207/report.json')
    audit,audit_id=load(f'results/cpu-sana-service-audit-{suffix}-20261207/report.json')
    result=dict(source=identity,audit=audit_id,maximum_rss_kib=data['maximum_rss_kib'],
        audited={k:v for k,v in audit.items() if k.endswith('_checked')},cases=[],
        frozen_allocation=allocation(suffix))
    for case in data['cases'][1:]:
        work={k:sum(l['work'].get(k,0) for l in case['layers']) for k in WORK}
        result['cases'].append(dict(mode=case['mode'],quality=case['quality'],output_identity=case['output_identity'],work=work,
            peak_admitted_work_ticks=max(l['work'].get('peak_admitted_work_ticks',0) for l in case['layers'])))
    return result


def main():
    result=dict(status='complete',conditions=[summarize(s) for s in ('128','256','256-condition1')],
        interpretation='All four fresh admitted variants trail zero-point8 image PSNR on both256 conditions. Frozen allocation diagnoses rejected cheap rows but does not establish causal final-quality attribution.')
    p=CENTRAL/'.research-local/autonomous-20261205/service-decoder-summary.json'
    p.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for c in result['conditions'][1:]:
        print(c['source']['path'],c['frozen_allocation']['policies'])


if __name__=='__main__':
    main()
