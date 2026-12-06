"""Run frozen-source recoding screen and independent histogram audit sequentially."""
import json
from pathlib import Path
import shutil
import subprocess
import time

central=Path.cwd();repo=central/'code/tensor-inference-experiments';ops=central/'.research-local/autonomous-20261205'
statepath=ops/'centered-carry-queue-state.json';assert not statepath.exists()
source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
state=dict(status='running',source=source,jobs=[])
jobs=[('centered-carry-codes-20261207','probe_centered_carry_codes.py','results/range-carry-precision-20261206/report.json'),('centered-carry-codes-audit-20261207','audit_centered_carry_codes.py','results/centered-carry-codes-20261207/report.json')]
for name,script,parent in jobs:
 assert shutil.disk_usage('/mnt/c').free>4*1024**3
 assert not subprocess.check_output(['git','status','--porcelain'],cwd=repo)
 assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()==source
 command=['systemd-run','--user','--quiet','--scope','-p','MemoryMax=1200M','-p','MemorySwapMax=0','-p','CPUQuota=200%','env','HF_HUB_OFFLINE=1','OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','.venv/bin/python','scripts/'+script,'--source',parent,'--output','results/'+name]
 log=ops/(name+'.log');item=dict(status='running',command=command,started=time.time(),log=log.name,output='results/'+name);state['jobs'].append(item);statepath.write_text(json.dumps(state,indent=2)+'\n')
 with log.open('wb') as stream:result=subprocess.run(command,cwd=repo,stdout=stream,stderr=subprocess.STDOUT)
 item.update(status='complete' if result.returncode==0 else 'failed',returncode=result.returncode,finished=time.time());statepath.write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(item),flush=True)
 if result.returncode:
  state['status']='failed';statepath.write_text(json.dumps(state,indent=2)+'\n');raise SystemExit(result.returncode)
state['status']='complete';statepath.write_text(json.dumps(state,indent=2)+'\n')
