import json
from pathlib import Path
import shutil
import subprocess
import time

central = Path.cwd()
repo = central / 'code/tensor-inference-experiments'
ops = central / '.research-local/autonomous-20261205'
state_path = ops / 'fixed-headroom-queue-state.json'
assert not state_path.exists()
source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo)
state = dict(status='running', source=source, jobs=[])
for size, h in [(128, 0), *[(256, h) for h in range(7)]]:
    assert shutil.disk_usage('/mnt/c').free > 4 * 1024**3
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip() == source
    destination = f'cpu-sana-h{h}-quality{size}-20261206'
    arguments = ['--reference', f'results/cpu-sana-reference{size}-20261206/report.json', '--batch-proof', 'results/producer-batch-source-stats-full48-20261206/report.json', '--scope', 'results/supported-winograd-schedules-20261206/report.json', '--regions-per-batch', '16', '--headroom', str(h), '--output', 'results/' + destination]
    if h == 6:
        arguments.extend(['--previous', 'results/cpu-sana-source-stats256-20261206/report.json'])
    command = ['systemd-run', '--user', '--quiet', '--scope', '-p', 'MemoryMax=1800M', '-p', 'MemorySwapMax=0', '-p', 'CPUQuota=200%', 'env', 'HF_HUB_OFFLINE=1', 'HF_DATASETS_OFFLINE=1', 'OPENBLAS_NUM_THREADS=2', 'OMP_NUM_THREADS=2', '.venv/bin/python', 'scripts/probe_cpu_sana_quantization.py', *arguments]
    log = ops / f'fixed-headroom-h{h}-{size}.log'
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
