"""Summarize causal early profiles and preserve complete transform-plane counts."""
import json
from pathlib import Path
import numpy as np
root=Path.cwd();runs=[];planes=[]
for suffix in ('128','256','256-condition1'):
    causal=json.loads((root/f'results/refinement-causal-early-join-{suffix}-20261207/report.json').read_text())
    old=json.loads((root/f'results/refinement-early-join-{suffix}-20261207/report.json').read_text())
    nn=json.loads((root/f'results/cpu-sana-refinement-service-{suffix}-20261207/report.json').read_text())
    assert causal['status']==old['status']==nn['status']=='complete'
    cases=[]
    for c in causal['cases']:
        chosen=[]
        for p in c['profiles']:
            cfg=p['configuration']
            if cfg['correction_step_ticks']==4 and cfg['context_gap_ticks']==0:
                previous=next(p for p in next(x for x in old['cases'] if x['mode']==c['mode'])['profiles'] if p['configuration']==cfg)
                chosen.append(dict(configuration=cfg,causal=p['result'],unpartitioned_diagnostic=previous['result'],layers=p['layers']))
        cases.append(dict(mode=c['mode'],quality=c['quality'],profiles=chosen))
    runs.append(dict(suffix=suffix,maximum_rss_kib=causal['maximum_rss_kib'],cases=cases))
    for c in nn['cases']:
        if not c['mode'].startswith('adaptive9-'):continue
        with np.load(root/f'results/cpu-sana-refinement-service-{suffix}-20261207'/c['row_trace']['arrays'],allow_pickle=False) as arrays:
            for layer in c['row_trace']['layers']:
                steps=np.zeros(16,np.int64);degree=np.zeros(16,np.int64);reject=np.zeros(16,np.int64)
                for g in layer['groups']:
                    selected=arrays[g['arrays']['selected_degree']['key']]
                    candidate=arrays[g['arrays']['candidate_degree']['key']]
                    steps+=4*selected.sum(axis=1,dtype=np.int64)
                    degree+=candidate.sum(axis=1,dtype=np.int64)
                    reject+=(candidate>8).sum(axis=1)
                planes.append(dict(suffix=suffix,mode=c['mode'],layer=layer['layer'],selected_steps_per_plane=steps.tolist(),candidate_degree_sum_per_plane=degree.tolist(),rows_exceeding_eight_per_plane=reject.tolist()))
print(json.dumps(dict(status='complete',causal_profiles=144,causal_layer_profiles=864,unpartitioned_diagnostic_profiles=144,runs=runs,plane_statistics=planes,limitations=['Unpartitioned reference assumes all captured layer sources available and is not a causal neural-network schedule.','Causal composition drains each selected materialized layer; totals exclude intervening neural operations and do not implement optimal layer fusion.','Same preexisting measured codes/quality; no new NN execution, task validation, real hardware timing or energy.','Plane role/correction correlation does not establish a causal numerical-error mechanism.']),indent=2))
