"""Placement equivalence and graph-route controls; bounded sequential CPU."""
import json
from pathlib import Path
import shutil
import subprocess
import time

central=Path.cwd()
repo=central/'code/tensor-inference-experiments'
ops=central/'.research-local/autonomous-20261205'
state_path=ops/'owned-source-queue-state.json'
assert not state_path.exists()
source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
state=dict(status='running',source=source,predeclared_policies=['fixed-h1','exponent-only-p5'],scope='placement equivalence and all/eligible/shared graph route controls; two reused256px conditions',jobs=[])
jobs=[]
def add(size,condition,policy,route,placement,comparison=None):
    suffix='' if condition==0 else '-condition1'
    destination=f'cpu-sana-owned-{policy}-{route}-{placement}-{size}{suffix}-20261206'
    arguments=['--reference',f'results/cpu-sana-reference{size}{suffix}-20261206/report.json','--batch-proof','results/producer-batch-source-stats-full48-20261206/report.json','--scope','results/supported-winograd-schedules-20261206/report.json','--regions-per-batch','16','--route-policy',route,'--source-placement',placement]
    arguments += ['--headroom','1'] if policy=='fixed-h1' else ['--observer','exponent-only','--tolerance-bits','5']
    if comparison is not None:arguments += ['--equivalent-to',comparison]
    jobs.append((arguments,destination))
    return 'results/'+destination+'/report.json'
pilot=add(128,0,'fixed-h1','all','consumer','results/cpu-sana-h1-quality128-20261206/report.json')
add(128,0,'fixed-h1','all','writer',pilot)
for condition in (0,1):
    suffix='' if condition==0 else '-condition1'
    for policy in ('fixed-h1','exponent-only-p5'):
        previous=f'results/cpu-sana-h1-quality256{suffix}-20261206/report.json' if policy=='fixed-h1' else f'results/cpu-sana-dynamic-exponent-only-p5-256{suffix}-20261206/report.json'
        control=add(256,condition,policy,'all','consumer',previous)
        add(256,condition,policy,'all','writer',control)
        eligible=add(256,condition,policy,'eligible','consumer')
        add(256,condition,policy,'eligible','writer',eligible)
        add(256,condition,policy,'shared','consumer')
assert len(jobs)==22
for arguments,destination in jobs:
    assert shutil.disk_usage('/mnt/c').free>4*1024**3
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()==source
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=repo)
    command=['systemd-run','--user','--quiet','--scope','-p','MemoryMax=1800M','-p','MemorySwapMax=0','-p','CPUQuota=200%','env','HF_HUB_OFFLINE=1','HF_DATASETS_OFFLINE=1','OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','.venv/bin/python','scripts/probe_cpu_sana_quantization.py',*arguments,'--output','results/'+destination]
    log=ops/(destination+'.log')
    item=dict(status='running',command=command,started=time.time(),log=log.name,output='results/'+destination)
    state['jobs'].append(item);state_path.write_text(json.dumps(state,indent=2)+'\n')
    with log.open('wb') as stream:result=subprocess.run(command,cwd=repo,stdout=stream,stderr=subprocess.STDOUT)
    item.update(status='complete' if result.returncode==0 else 'failed',returncode=result.returncode,finished=time.time());state_path.write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(item),flush=True)
    if result.returncode:
        state['status']='failed';state_path.write_text(json.dumps(state,indent=2)+'\n');raise SystemExit(result.returncode)
state['status']='complete';state_path.write_text(json.dumps(state,indent=2)+'\n')
