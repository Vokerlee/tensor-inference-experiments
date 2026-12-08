import gzip,json
from collections import Counter,defaultdict
from pathlib import Path
root=Path.cwd();base=root/'reports/statistics/2026-12-08-coherent-equality/results/coherent-minus-current24-20261208';report=json.loads(gzip.decompress((base/'report.json.gz').read_bytes()));calls={c['layer']:c for c in report['cases'][0]['calls']};totals=Counter();layers=defaultdict(Counter)
with gzip.open(base/'source-headers.jsonl.gz','rt') as stream:
 for line in stream:
  record=json.loads(line);shape=calls[record['layer']]['output_shape'];n=shape[1]
  for group in record['groups']:
   k=group['source_identity']['shape'][-1];orbits={tuple(o['coordinate']):o for o in group['orbits']}
   for panel in group['panels']:
    columns=min(128,n-panel['panel_start'])
    for item in panel['orbits']:
     source=orbits[tuple(item['coordinate'])];old=sum(item['issued_vectors_by_piece']);before=old*k*columns
     eligible=k<=128 and len(source['code_support'])==3 and all(item['weight_support'])
     if eligible:
      sr,si=source['code_support'][:2];new=2*sum(a or b for a,b in zip(sr,si,strict=True));assert new<=old
      contexts_new=2*int(bool(new));weight_new=contexts_new*2*k*columns
     else:new=old;contexts_new=sum(v>0 for v in item['issued_vectors_by_piece']);weight_new=contexts_new*k*columns
     contexts_old=sum(v>0 for v in item['issued_vectors_by_piece'])
     row=dict(baseline_vectors=old,packed_vectors=new,baseline_valid_macs=before,packed_valid_macs=new*(2*k if eligible else k)*columns,baseline_native_contexts=contexts_old,packed_native_contexts=contexts_new,baseline_useful_context_bytes=contexts_old*k*columns,packed_useful_context_bytes=weight_new,baseline_padded_program_bytes=contexts_old*256*128,packed_padded_program_bytes=contexts_new*256*128)
     totals.update(row);layers[record['layer']].update(row)
assert totals['baseline_vectors']==639216
result=dict(status='complete',scope='Counterfactual replay of all591 complete CURRENT fixed-minus headers, all24 layers; unchanged numerical codes. No new whole forward.',totals=dict(totals),layers={k:dict(v) for k,v in layers.items()},limitations=['Static shape+prepared-support admission:K<=128, complex3form and allthreepreparedformsactive. Source union flags are existing metadata. This is a known real embedding, not a new identity.', 'All source/input/output arrays retain their old quantization; native2dot equality verified separately on12 frozen operators, not a complete new adapter/full-network execution.','Both valid MACs and useful W context bytes may increase even when padded programs/returns decrease. Prepared family capacity, actual ports/data rearrangement, source observer and inverse work are not optimized or free.','No physical energy or clock prediction; padding/valid-slot energy must be separate. No more crops before a complete-budget cost gate.'])
out=root/'results/packed-complex-two-dot-private-20261208/current-headers.json';out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
