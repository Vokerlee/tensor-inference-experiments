"""Bind portable encoded controls to original preserved GPU results."""
import json
from pathlib import Path
import sys
import hashlib
import math

ROOT=Path(__file__).parent
EXPERIMENTS=ROOT.parents[1]/'code/tensor-inference-experiments'
sys.path.insert(0,str(EXPERIMENTS/'scripts'))
import numpy as np
from array_evidence_audit import digest,verify_array_identity
old=ROOT/'ltx-3d-hybrid-full-20261202'
new=EXPERIMENTS/'results/ltx-encoded-controls-compact-20261202'
a=json.loads((old/'report.json').read_text());b=json.loads((new/'report.json').read_text())
assert a['status']==b['status']=='complete' and len(a['operators'])==len(b['operators'])==45
report=dict(status='running',script_sha256=digest(Path(__file__)),original_report_sha256=digest(old/'report.json'),portable_report_sha256=digest(new/'report.json'),operators=[])
path=ROOT/'ltx-portable-encoded-regression-20261202.json'
matched=identities=metrics=0
native_metric_maximum_difference=0.0
for prior,current in zip(a['operators'],b['operators']):
    assert prior['operator']==current['operator'] and prior['layer']==current['layer']
    assert digest(old/prior['arrays'])==prior['arrays_sha256'] and digest(new/current['arrays'])==current['arrays_sha256']
    with np.load(old/prior['arrays']) as x,np.load(new/current['arrays']) as y:
        for key in y.files:
            if key=='native_regions':
                continue
            assert x[key].dtype==y[key].dtype and x[key].shape==y[key].shape and x[key].tobytes()==y[key].tobytes(),(prior['operator'],key)
            matched+=1
    old_native=prior['native_bf16_relative_rms'];new_native=current['native_vs_fp64']['relative_rms']
    assert math.isclose(old_native,new_native,rel_tol=1e-14,abs_tol=0)
    native_metric_maximum_difference=max(native_metric_maximum_difference,abs(old_native-new_native))
    for previous,item in zip(prior['schemes'],current['schemes']):
        assert previous['scheme']==item['scheme']
        for key in ['pooled_sse','relative_rms','maximum_region_relative_rms']:
            assert previous[key]==item[key],(current['operator'],item['scheme'],key)
            metrics+=1
        if 'receiving_reused_from' not in item:
            with np.load(old/previous['arrays']) as operands:
                for key in ('weight_codes','weight_scales'):
                    verify_array_identity(operands[key],item['encoded_weight_identities'][key]);identities+=1
    report['operators'].append(dict(operator=prior['operator'],matched=True))
    path.write_text(json.dumps(report,indent=2)+'\n')
report.update(status='complete',byte_exact_arrays=matched,exact_weight_identities=identities,exact_metric_values=metrics,native_metric_maximum_absolute_difference=native_metric_maximum_difference,native_metric_note="Original metric reduces squared errors globally; portable metric reduces by region then sums. FP64 last-bit differences are expected and independently audited.")
path.write_text(json.dumps(report,indent=2)+'\n')
print('PASS',matched,identities,metrics,flush=True)
