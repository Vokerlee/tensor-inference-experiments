import json
from pathlib import Path
import shutil
import subprocess
import time

central = Path.cwd()
repo = central / 'code/tensor-inference-experiments'
ops = central / '.research-local/autonomous-20261205'
state_path = ops / 'fixed-headroom-condition1-state.json'
assert not state_path.exists()
source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
state = dict(status='running', source=source, jobs=[])
jobs = [('reference', 'probe_cpu_sana_decoder.py', ['--inputs', 'results/decoder-inputs-20261123', '--index', '1', '--latent-size', '8', '--repeats', '2'], 'cpu-sana-reference256-condition1-20261206')]
for h in (0, 1, 2, 6):
    jobs.append((f'h{h}', 'probe_cpu_sana_quantization.py', ['--reference', 'results/cpu-sana-reference256-condition1-20261206/report.json', '--batch-proof', 'results/producer-batch-source-stats-full48-20261206/report.json', '--scope', 'results/supported-winograd-schedules-20261206/report.json', '--regions-per-batch', '16', '--headroom', str(h)], f'cpu-sana-h{h}-quality256-condition1-20261206'))
for name, script, arguments, destination in jobs:
    assert shutil.disk_usage('/mnt/c').free > 4 * 1024**3
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip() == source
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo)
    command = ['systemd-run', '--user', '--quiet', '--scope', '-p', 'MemoryMax=1800M', '-p', 'MemorySwapMax=0', '-p', 'CPUQuota=200%', 'env', 'HF_HUB_OFFLINE=1', 'HF_DATASETS_OFFLINE=1', 'OPENBLAS_NUM_THREADS=2', 'OMP_NUM_THREADS=2', '.venv/bin/python', 'scripts/' + script, *arguments, '--output', 'results/' + destination]
    log = ops / f'fixed-headroom-condition1-{name}.log'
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
