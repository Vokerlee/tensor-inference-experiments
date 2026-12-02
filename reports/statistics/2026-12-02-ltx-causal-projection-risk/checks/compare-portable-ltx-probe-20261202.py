"""Byte-level regression of explicit-argument LTX probes against discovery."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parents[2]
old=root/'.research-local/autonomous-20261130/ltx-main-projection-risk-probe-20261202'
new=root/'code/tensor-inference-experiments/results/ltx-portable-projection-probe-20261202'
out=Path(__file__).with_suffix('.json');assert not out.exists()
a=json.loads((old/'report.json').read_text());b=json.loads((new/'report.json').read_text())
assert a['status']==b['status']=='complete' and a['settings']==b['settings'] and a['summary']==b['summary']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files=[]
for kind in ['weights','calls']:
 assert len(a[kind])==len(b[kind])
 for x,y in zip(a[kind],b[kind],strict=True):
  assert x==y,(kind,x.get('checkpoint_key'))
  assert sha(old/x['arrays'])==x['arrays_sha256']==sha(new/y['arrays'])
  files.append({'file':x['arrays'],'sha256':x['arrays_sha256'],'kind':kind})
result={'status':'complete','scope':__doc__,'script_sha256':sha(Path(__file__)),
        'reference_report_sha256':sha(old/'report.json'),'portable_report_sha256':sha(new/'report.json'),
        'files_checked':len(files),'weights_checked':len(b['weights']),'calls_checked':len(b['calls']),
        'all_containers_match_bytes':True,'files':files}
out.write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k!='files'})
