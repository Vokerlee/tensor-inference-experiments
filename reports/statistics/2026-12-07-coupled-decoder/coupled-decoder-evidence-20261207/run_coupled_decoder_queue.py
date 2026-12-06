import json
from pathlib import Path
import shutil,subprocess,time
central=Path.cwd();repo=central/'code/tensor-inference-experiments';ops=central/'.research-local/autonomous-20261205'
statepath=ops/'coupled-decoder-queue-state.json';assert not statepath.exists()
source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
state=dict(status='running',source=source,predeclared_limits=[8],predeclared_coupled=['range-carry-s4-g1','range-carry-s8-g1','range-carry-s8-g1.5'],record_rows=True,jobs=[])
for size,cond in ((128,0),(256,0),(256,1)):
 suffix='' if cond==0 else '-condition1'
 name=f'cpu-sana-coupled-{size}{suffix}-20261207'
 assert shutil.disk_usage('/mnt/c').free>4*1024**3
 assert not subprocess.check_output(['git','status','--porcelain'],cwd=repo)
 assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()==source
 command=['systemd-run','--user','--quiet','--scope','-p','MemoryMax=1800M','-p','MemorySwapMax=0','-p','CPUQuota=200%','env','HF_HUB_OFFLINE=1','HF_DATASETS_OFFLINE=1','OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','.venv/bin/python','scripts/probe_cpu_sana_post_controls.py','--baseline',f'results/cpu-sana-h1-quality{size}{suffix}-20261206/report.json','--previous-controls',f'results/cpu-sana-post-controls-{size}{suffix}-20261207/report.json','--degree-limits','8','--record-rows','--range-carry','--output','results/'+name]
 log=ops/(name+'.log');item=dict(status='running',command=command,started=time.time(),log=log.name,output='results/'+name);state['jobs'].append(item);statepath.write_text(json.dumps(state,indent=2)+'\n')
 with log.open('wb') as stream:result=subprocess.run(command,cwd=repo,stdout=stream,stderr=subprocess.STDOUT)
 item.update(status='complete' if result.returncode==0 else 'failed',returncode=result.returncode,finished=time.time());statepath.write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(item),flush=True)
 if result.returncode:
  state['status']='failed';statepath.write_text(json.dumps(state,indent=2)+'\n');raise SystemExit(result.returncode)
state['status']='complete';statepath.write_text(json.dumps(state,indent=2)+'\n')
