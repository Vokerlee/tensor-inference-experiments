import json
from pathlib import Path
import numpy as np
root=Path.cwd()
p=json.loads((root/'results/coherent-affine-source-screen-20261208/report.json').read_text())
a=json.loads((root/'results/coherent-affine-arbitrary-private-20261208/report.json').read_text())
ratios=[];zeros=0; finer=[]; sse={m:0. for m in ['legacy','joint-finer-only']}
for op in p['operators']:
 for group in op['groups']:
  for radius,step in zip(group['continuous_optimal_radii'],group['baseline']['steps'],strict=True):
   if radius==0:zeros+=1
   else:ratios.append(radius/(126*step))
  sse['legacy']+=sum(group['baseline']['source_sse'])
  sse['joint-finer-only']+=sum(group['cases']['joint-finer-only']['source_sse'])
rows=[]
for before,after in zip(p['operators'],a['operators'],strict=True):
 cases={}
 for m in after['groups'][0]['cases']:
  cases[m]=sum(sum(g['cases'][m]['source_sse']) for g in after['groups'])
 base=sum(sum(g['baseline']['source_sse']) for g in before['groups'])
 rows.append(dict(capture=before['capture'],layer=before['layer'],baseline_sse=base,arbitrary_source_sse=cases))
array=np.asarray(ratios)
result=dict(status='complete',nonzero_radius_rows=len(ratios),already_constant_rows=zeros,optimistic_unbounded_continuous_radius_ratio_quantiles=dict(zip(['min','p10','median','p90','max'],np.quantile(array,[0,.1,.5,.9,1]).tolist(),strict=True)),optimistic_additional_bit_eligible_rows=int(np.count_nonzero(array<=62/126)),source_sse=sse,operators=rows,limitations=['Continuous radius is an optimistic lower bound ignoring integer-center bounds and FP rounding, not a reconstruction-quality bound.', 'Seven-bit comparison uses the same conservative guard rule (62 rather than126); fixed source resolution and no clipping. It does NOT rule out accepting larger error or other algorithms.','Already-constant zero-radius rows are excluded from additional-bit opportunity; the existing zero support is unchanged.'])
(root/'results/coherent-affine-arbitrary-private-20261208/ceiling.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
