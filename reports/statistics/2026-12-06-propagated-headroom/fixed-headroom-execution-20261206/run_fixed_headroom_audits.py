import json
from pathlib import Path
import shutil
import subprocess
import time

central = Path.cwd()
repo = central / 'code/tensor-inference-experiments'
ops = central / '.research-local/autonomous-20261205'
state_path = ops / 'fixed-headroom-audit-state.json'
assert not state_path.exists()
state = dict(status='running', jobs=[])
for size, h in [(128, 0), *[(256, h) for h in range(7)]]:
    assert shutil.disk_usage('/mnt/c').free > 4 * 1024**3
    source = f'results/cpu-sana-h{h}-quality{size}-20261206/report.json'
    assert json.loads((repo / source).read_text())['status'] == 'complete'
    destination = f'cpu-sana-h{h}-audit{size}-20261206'
    command = ['systemd-run', '--user', '--quiet', '--scope', '-p', 'MemoryMax=1000M', '-p', 'MemorySwapMax=0', '-p', 'CPUQuota=200%', 'env', 'OPENBLAS_NUM_THREADS=2', 'OMP_NUM_THREADS=2', '.venv/bin/python', 'scripts/audit_cpu_sana_quantization.py', '--source', source, '--output', 'results/' + destination]
    log = ops / f'fixed-headroom-audit-h{h}-{size}.log'
    item = dict(status='running', command=command, started=time.time(), log=log.name, output='results/' + destination)
    state['jobs'].append(item)
    state_path.write_text(json.dumps(state, indent=2) + '\n')
    with log.open('wb') as stream:
        result = subprocess.run(command, cwd=repo, stdout=stream, stderr=subprocess.STDOUT)
    item.update(status='complete' if result.returncode == 0 else 'failed', returncode=result.returncode, finished=time.time())
    state_path.write_text(json.dumps(state, indent=2) + '\n')
    print(json.dumps(item), flush=True)
    if result.returncode:
        state['status'] = 'failed'
        state_path.write_text(json.dumps(state, indent=2) + '\n')
        raise SystemExit(result.returncode)
state['status'] = 'complete'
state_path.write_text(json.dumps(state, indent=2) + '\n')
