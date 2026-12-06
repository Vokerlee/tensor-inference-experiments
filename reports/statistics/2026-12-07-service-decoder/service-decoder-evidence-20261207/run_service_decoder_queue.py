"""Fresh decoder trajectories for four predeclared service rules and controls."""
import json
from pathlib import Path
import shutil,subprocess,time
central=Path.cwd();repo=central/'code/tensor-inference-experiments';ops=central/'.research-local/autonomous-20261205'
statepath=ops/'service-decoder-queue-state.json';assert not statepath.exists()
source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
policies=['service-s8-half-b8','service-s8-half-b32','service-s8-one-b8','service-s8-one-b32']
state=dict(status='running',source=source,predeclared_policies=policies,degree_limits=[4,8],jobs=[])
for suffix in ('128','256','256-condition1'):
 name=f'cpu-sana-service-{suffix}-20261207'
 assert shutil.disk_usage('/mnt/c').free>4*1024**3
 assert not subprocess.check_output(['git','status','--porcelain'],cwd=repo)
 assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()==source
 oldsuffix=suffix.replace('256-condition1','256-condition1')
 size=suffix.split('-')[0];cond='' if 'condition1' not in suffix else '-condition1'
 command=['systemd-run','--user','--quiet','--scope','-p','MemoryMax=1800M','-p','MemorySwapMax=0','-p','CPUQuota=200%','env','HF_HUB_OFFLINE=1','HF_DATASETS_OFFLINE=1','OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','.venv/bin/python','scripts/probe_cpu_sana_post_controls.py','--baseline',f'results/cpu-sana-h1-quality{size}{cond}-20261206/report.json','--previous-controls',f'results/cpu-sana-refinement-service-{oldsuffix}-20261207/report.json','--degree-limits','4','8','--record-rows','--service-policies',*policies,'--output','results/'+name]
 log=ops/(name+'.log');item=dict(status='running',command=command,started=time.time(),log=log.name,output='results/'+name);state['jobs'].append(item);statepath.write_text(json.dumps(state,indent=2)+'\n')
 with log.open('wb') as stream:result=subprocess.run(command,cwd=repo,stdout=stream,stderr=subprocess.STDOUT)
 item.update(status='complete' if result.returncode==0 else 'failed',returncode=result.returncode,finished=time.time());statepath.write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(item),flush=True)
 if result.returncode:
  state['status']='failed';statepath.write_text(json.dumps(state,indent=2)+'\n');raise SystemExit(result.returncode)
state['status']='complete';statepath.write_text(json.dumps(state,indent=2)+'\n')
