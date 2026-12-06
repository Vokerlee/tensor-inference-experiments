import json
from pathlib import Path
import shutil,subprocess,time
central=Path.cwd();repo=central/'code/tensor-inference-experiments';ops=central/'.research-local/autonomous-20261205'
statepath=ops/'refinement-service-projection-state.json';assert not statepath.exists()
state=dict(status='running',source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),jobs=[])
jobs=[]
for suffix in ('128','256','256-condition1'):
 jobs.append(('audit_cpu_sana_post_controls.py',suffix,f'cpu-sana-refinement-service-audit-{suffix}-20261207'))
for suffix in ('128','256','256-condition1'):
 jobs.append(('probe_refinement_service.py',suffix,f'refinement-service-projection-{suffix}-20261207'))
for script,suffix,name in jobs:
 assert shutil.disk_usage('/mnt/c').free>4*1024**3
 assert not subprocess.check_output(['git','status','--porcelain'],cwd=repo)
 assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()==state['source']
 command=['systemd-run','--user','--quiet','--scope','-p','MemoryMax=1000M','-p','MemorySwapMax=0','-p','CPUQuota=200%','env','HF_HUB_OFFLINE=1','HF_DATASETS_OFFLINE=1','OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','.venv/bin/python','scripts/'+script,'--source',f'results/cpu-sana-refinement-service-{suffix}-20261207/report.json','--output','results/'+name]
 log=ops/(name+'.log');item=dict(status='running',command=command,started=time.time(),log=log.name,output='results/'+name);state['jobs'].append(item);statepath.write_text(json.dumps(state,indent=2)+'\n')
 with log.open('wb') as stream:result=subprocess.run(command,cwd=repo,stdout=stream,stderr=subprocess.STDOUT)
 item.update(status='complete' if result.returncode==0 else 'failed',returncode=result.returncode,finished=time.time());statepath.write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(item),flush=True)
 if result.returncode:
  state['status']='failed';statepath.write_text(json.dumps(state,indent=2)+'\n');raise SystemExit(result.returncode)
state['status']='complete';statepath.write_text(json.dumps(state,indent=2)+'\n')
