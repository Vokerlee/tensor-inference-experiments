import json
from pathlib import Path
import shutil
import subprocess
import time

central = Path.cwd()
repo = central/'code/tensor-inference-experiments'
ops = central/'.research-local/autonomous-20261205'
previous = json.loads((ops/'dynamic-headroom-queue-state.json').read_text())
assert previous['status'] == 'complete' and len(previous['jobs']) == 15
state = dict(status='running',jobs=[])
path = ops/'dynamic-headroom-audit-state.json'
assert not path.exists()
for job in previous['jobs']:
    source = job['output']+'/report.json'
    report = json.loads((repo/source).read_text())
    scripts = ['audit_cpu_sana_quantization.py']
    if report['settings']['observer'] != 'fixed':
        scripts.append('audit_dynamic_source_selection.py')
    for script in scripts:
        assert shutil.disk_usage('/mnt/c').free > 4*1024**3
        kind = 'quality-audit' if script.startswith('audit_cpu') else 'metadata-audit'
        destination = job['output'].replace('cpu-sana-dynamic-','cpu-sana-dynamic-'+kind+'-')
        command = ['systemd-run','--user','--quiet','--scope','-p','MemoryMax=1000M','-p','MemorySwapMax=0','-p','CPUQuota=200%','env','OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','.venv/bin/python','scripts/'+script,'--source',source,'--output',destination]
        log = ops/(Path(destination).name+'.log')
        item = dict(status='running',command=command,started=time.time(),log=log.name,output=destination)
        state['jobs'].append(item)
        path.write_text(json.dumps(state,indent=2)+'\n')
        with log.open('wb') as stream:
            result = subprocess.run(command,cwd=repo,stdout=stream,stderr=subprocess.STDOUT)
        item.update(status='complete' if result.returncode==0 else 'failed',returncode=result.returncode,finished=time.time())
        path.write_text(json.dumps(state,indent=2)+'\n')
        print(json.dumps(item),flush=True)
        if result.returncode:
            state['status']='failed';path.write_text(json.dumps(state,indent=2)+'\n');raise SystemExit(result.returncode)
state['status']='complete'
path.write_text(json.dumps(state,indent=2)+'\n')
