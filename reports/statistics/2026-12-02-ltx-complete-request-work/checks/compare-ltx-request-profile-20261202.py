"""Bind portable work profiles to the original pilot and actual native shapes."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).parent
EXPERIMENTS=ROOT.parents[1]/'code/tensor-inference-experiments'
sys.path.insert(0,str(EXPERIMENTS/'scripts'))
from array_evidence_audit import digest
old=ROOT/'ltx-request-meta-pilot-20261202/report.json'
new=EXPERIMENTS/'results/ltx-full-request-shapes-20261202/report.json'
a,b=[json.loads(p.read_text()) for p in (old,new)]
assert a['status']==b['status']=='complete' and len(a['scopes'])==len(b['scopes'])==6
assert a['text_encoder_one_prompt']==b['text_encoder_one_prompt']['geometry']
records=[]
for before,after in zip(a['scopes'],b['scopes']):
    for key in ('frames','height','width','latent_shape','denoiser_guidance_batch','text_prompt_calls'):assert before[key]==after[key]
    for key in ('decoder','denoiser_one_call'):assert before[key]==after[key]['geometry']
    for x,y in zip(before['step_cases'],after['step_cases']):
        for key in x:assert x[key]==y[key]
    if after['frames']==9:
        capture=EXPERIMENTS/f"results/ltx-bitchecked-native{after['height']}-20261202/report.json"
        native=json.loads(capture.read_text());calls=after['decoder']['geometry']['convolution_calls']
        assert len(calls)==len(native['calls'])==45
        for measured,original in zip(calls,native['calls']):
            assert measured['name'].removeprefix('decoder.')==original['layer']
            for key in ('input_shape','output_shape','macs'):assert measured[key]==original[key]
        native_sha=digest(capture)
    else:native_sha=None
    records.append(dict(frames=after['frames'],height=after['height'],width=after['width'],guidance_batch=after['denoiser_guidance_batch'],pilot_geometry_and_cold_requests_exact=True,native_capture_sha256=native_sha))
report=dict(status='complete',script_sha256=digest(Path(__file__)),original_pilot_sha256=digest(old),portable_report_sha256=digest(new),scopes=records,projection_records=sum(len(row['decoder']['linear_projections'])+len(row['denoiser_one_call']['linear_projections']) for row in b['scopes'])+len(b['text_encoder_one_prompt']['linear_projections']))
(ROOT/'ltx-request-regression-20261202.json').write_text(json.dumps(report,indent=2)+'\n')
print('PASS',len(records),'scopes',report['projection_records'],'projections',flush=True)
