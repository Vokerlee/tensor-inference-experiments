import json, shutil, subprocess, sys, time
from pathlib import Path
ops=Path(__file__).resolve().parent
root=ops.parents[1]/'code/tensor-inference-experiments'
name=sys.argv[1]
command=['systemd-run','--user','--quiet','--scope','--unit=phd-'+name,'-p','MemoryMax=200M','-p','MemorySwapMax=0','-p','CPUQuota=100%','env','OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=1','HF_HUB_OFFLINE=1',str(root/'.venv/bin/python'),str(ops/'bounded-research-profile.py'),*sys.argv[2:]]
minimum=shutil.disk_usage('/mnt/c').free
if minimum<2.5*1024**3: raise RuntimeError('host space below bounded research guard')
record=dict(status='running',started=time.time(),command=command,host_minimum=minimum)
state=ops/(name+'-state.json')
def save(): state.write_text(json.dumps(record,indent=2)+'\n')
save()
with (ops/(name+'.log')).open('wb') as stream:
    process=subprocess.Popen(command,cwd=root,stdout=stream,stderr=subprocess.STDOUT)
    while process.poll() is None:
        minimum=min(minimum,shutil.disk_usage('/mnt/c').free)
        record['host_minimum']=minimum
        if minimum<2.5*1024**3:
            record['host_guard_triggered']=True
            subprocess.run(['systemctl','--user','stop','phd-'+name+'.scope'],check=True)
            break
        save()
        time.sleep(0.2)
    record.update(status='complete' if process.wait()==0 else 'failed',exit_code=process.returncode,finished=time.time())
    save()
print(json.dumps(record))
