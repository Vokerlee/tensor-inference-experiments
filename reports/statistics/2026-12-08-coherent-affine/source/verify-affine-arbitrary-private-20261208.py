import json
from pathlib import Path
import numpy as np
import torch
from array_evidence_audit import digest
from complex_winograd import scheme
from frozen_spatial_inputs import operators
from coherent_affine_pair import quantize
from probe_coherent_affine_ranges import row_sse
root=Path.cwd()
pot_path=root/'results/coherent-affine-source-screen-20261208/report.json'
arb_path=root/'results/coherent-affine-arbitrary-private-20261208/report.json'
pot=json.loads(pot_path.read_text());arb=json.loads(arb_path.read_text())
parent=json.loads((root/pot['parent_report']).read_text());work=root/parent['work_report']
torch.set_num_threads(2)
records={ (o['capture'],o['layer']):(o,p) for o,p in zip(arb['operators'],pot['operators'],strict=True)}
checked=0;rule_mismatches=dict(midpoint=0,mean=0);interval_violations=0
ratio_steps={m:[] for m in arb['summary']};relative_sse={m:[] for m in arb['summary']}
for identity,data,weight,_ in operators(root,work):
 key=(identity['capture'],identity['layer'])
 if key not in records:continue
 record,previous=records.pop(key)
 maps=scheme();values=(maps.input@torch.from_numpy(data['patches']).to(torch.complex64)@maps.input.t()).permute(2,3,0,1).contiguous().numpy()
 for group,old in zip(record['groups'],previous['groups'],strict=True):
  i,j=group['orbit'];start=group['channel_start'];source=values[i,j,:,start:start+256]
  for method,case in group['cases'].items():
   steps=np.asarray(case['steps'],np.float32);centers=np.asarray(case['centers'],np.int8)
   codes=quantize(source,steps,centers,-1)
   np.testing.assert_array_equal(row_sse(source,codes,steps,centers),case['source_sse'])
   if method in rule_mismatches:
    if method=='midpoint':r=(source.real.astype(np.float64).min(axis=-1)+source.real.astype(np.float64).max(axis=-1))/2;v=-(source.imag.astype(np.float64).min(axis=-1)+source.imag.astype(np.float64).max(axis=-1))/2
    else:r=source.real.astype(np.float64).mean(axis=-1);v=-source.imag.astype(np.float64).mean(axis=-1)
    expected=np.clip(np.rint(np.stack((r,-v),axis=-1)/steps[:,None]),-127,127).astype(np.int8)
    rule_mismatches[method]+=int(np.count_nonzero(expected!=centers))
   ratios=steps.astype(np.float64)/old['baseline']['steps']
   ratio_steps[method].extend(ratios.tolist())
   for summary,step,center in zip(old['ranges'],steps,centers,strict=True):
    cs=(int(center[0]),-int(center[1]),int(center[0])-int(center[1]))
    for prefix,c in zip(('r','v','z'),cs,strict=True):
     interval_violations+=int(summary[prefix+'_min']/float(step)-c < -126-1e-10 or summary[prefix+'_max']/float(step)-c >126+1e-10)
  checked+=len(source)
 if not records:break
assert not records and interval_violations==0
summary={}
for method,ratios in ratio_steps.items():
 a=np.asarray(ratios)
 summary[method]=dict(step_ratio_quantiles=dict(zip(('min','p10','median','p90','max'),np.quantile(a,[0,.1,.5,.9,1]).tolist(),strict=True)),at_most_half_baseline_step_rows=int(np.count_nonzero(a<=.5)),at_most_quarter_baseline_step_rows=int(np.count_nonzero(a<=.25)),source_sse_ratio=arb['summary'][method]['source_sse']/pot['summary']['baseline_source_sse'])
report=dict(status='complete',rows=checked,exact_reconstruction_sse_checks=True,scalar_interval_violations=interval_violations,actual_center_rule_mismatches=rule_mismatches,summary=summary,parent_sha256=dict(pot=digest(pot_path),arbitrary=digest(arb_path)),limitations=['Only the actual-source replay and scalar constraints audited; exhaustive global optimality has not been independently proved. Nonzero midpoint/mean rule mismatch invalidates naming those rows exact implementations of the rule.','Step shrinkage is a geometric lower-bit opportunity, NOT accepted lower-bit quantization or actual packed traffic/energy.'])
out=root/'results/coherent-affine-arbitrary-private-20261208/verification.json';out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
