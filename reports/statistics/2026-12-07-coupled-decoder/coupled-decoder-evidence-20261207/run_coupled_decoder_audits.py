import json
from pathlib import Path
import subprocess, time
central=Path.cwd();repo=central/'code/tensor-inference-experiments';ops=central/'.research-local/autonomous-20261205'
statepath=ops/'coupled-decoder-audit-state.json';assert not statepath.exists()
state=dict(status='running',jobs=[])
for suffix in ('128','256','256-condition1'):
 name=f'cpu-sana-coupled-audit-{suffix}-20261207'
 command=['systemd-run','--user','--quiet','--scope','-p','MemoryMax=1000M','-p','MemorySwapMax=0','-p','CPUQuota=200%','env','OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','.venv/bin/python','scripts/audit_cpu_sana_post_controls.py','--source',f'results/cpu-sana-coupled-{suffix}-20261207/report.json','--output','results/'+name]
 log=ops/(name+'.log');item=dict(status='running',command=command,started=time.time(),log=log.name,output='results/'+name);state['jobs'].append(item);statepath.write_text(json.dumps(state,indent=2)+'\n')
 with log.open('wb') as stream:result=subprocess.run(command,cwd=repo,stdout=stream,stderr=subprocess.STDOUT)
 item.update(status='complete' if result.returncode==0 else 'failed',returncode=result.returncode,finished=time.time());statepath.write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(item),flush=True)
 if result.returncode:raise SystemExit(result.returncode)
state['status']='complete';statepath.write_text(json.dumps(state,indent=2)+'\n')
