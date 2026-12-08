"""PRIVATE exact-row mask gate; a reused code flag is not assumed free."""
import gzip,json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from coherent_pair_quantization import encode
from packed_complex_products import prepare
from post_control_batch_dots import direct
from packed_complex_contexts import project
root=Path.cwd();base=root/'reports/statistics/2026-12-08-coherent-equality/results/coherent-minus-current24-20261208';report=json.loads(gzip.decompress((base/'report.json.gz').read_bytes()));calls={c['layer']:c for c in report['cases'][0]['calls']}
with gzip.open(base/'source-headers.jsonl.gz','rt') as f:records=[json.loads(line) for line in f]
modes,_=project(records,calls);total=Counter();layers=defaultdict(Counter)
for record in records:
 layer=record['layer'];n=calls[layer]['output_shape'][1]
 for group in record['groups']:
  k=group['source_identity']['shape'][-1]
  for orbit in group['orbits']:
   i,j=orbit['coordinate']
   if (group['channel_start'],i,j) not in modes[layer].selected:continue
   r,im,diff=orbit['code_support'];flags=[a and b and not c for a,b,c in zip(r,im,diff,strict=True)];count=sum(flags)
   row=Counter(source_rows=len(flags),equal_nonzero_source_rows=count,extra_code_comparisons=len(flags)*k,extra_boolean_reductions=len(flags)*(k-1))
   for panel in group['panels']:
    columns=min(128,n-panel['panel_start'])
    row.update(masked_valid_mac_slots=2*k*columns*count,extra_integer_recombine_scalar_additions=2*columns*count,extra_raw_prefix_bytes=512*count,suppressed_valid_lhs_read_bytes=2*k*count)
   total.update(row);layers[layer].update(row)
# Independent randomized native exactness, with both ordinary and equal rows.
torch.set_num_threads(2);rng=np.random.default_rng(2180);checks=0
for k in (1,17,64,128):
 for n in (1,7,128):
  ar=rng.integers(-63,64,(13,k),dtype=np.int8);ai=rng.integers(-63,64,(13,k),dtype=np.int8);ai[::2]=ar[::2]
  wr=rng.integers(-63,64,(n,k),dtype=np.int8);wi=rng.integers(-63,64,(n,k),dtype=np.int8);p=prepare(wr,wi);flags=np.all(ar==ai,axis=-1)
  lhs=np.concatenate((ar,ai),axis=-1);lhs[flags,k:]=0
  r=direct(lhs,p.real)[0];i=direct(lhs,p.imag)[0];r0=r[flags].copy();r[flags]-=i[flags];i[flags]+=r0
  a,b,u,v=[x.astype(np.int64) for x in (ar,ai,wr.T,wi.T)]
  np.testing.assert_array_equal(r,a@u-b@v);np.testing.assert_array_equal(i,a@v+b@u);checks+=1
current=json.loads((root/'results/packed-complex-storage-profile-20261208/report.json').read_text())['cases'][0]['totals'];baseline=current['baseline']['valid_macs'];packed=current['packed-direct-components']['valid_macs']
result=dict(status='complete',native_synthetic_checks=checks,totals=dict(total),layers={k:dict(v) for k,v in layers.items()},baseline_valid_mac_slots=baseline,static_packed_valid_mac_slots=packed,remaining_unmasked_valid_slots=packed-total['masked_valid_mac_slots'],limitations=['PRIVATE support/count gate and synthetic primitive equality only; no native full decoder, service or physical gating-energy proof. Geometric valid-K remains2K; masked valid lanes are a separate proposed hardware category.','For qreal==qimag, reuse the same packed weight contexts but issue [qreal,0]; first return is P0, second P1, then real=P0-P1,imag=P0+P1. One raw prefix and two additions are required, not free direct-component retirement.', 'The source third-form-zero flag already exists in old coherent encoding, but a strong packed-only encoder could omit its code/reduction. Additional comparison/OR work is exposed; neither free flags nor a new detector novelty is assumed.','Producer-replication/transform hints may statically expose these rows. Do not start endless equality/hint grids; inspect layer localization and existing I015/I024/UCNN/RCA/SIRENA/HALO before promotion.','Suppressed useful LHS reads assume a realizable masked bank/address path; fixed256B input/128FP32 output capacity is unchanged. No extra learned or receiving decision product.'])
out=root/'results/packed-complex-equal-mask-gate-private-20261208';out.mkdir(exist_ok=False);(out/'report.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
