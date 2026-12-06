"""Predeclared global p4/p5 current-window comparisons; bounded sequential CPU."""
import json
from pathlib import Path
import shutil
import subprocess
import time

central = Path.cwd()
repo = central / 'code/tensor-inference-experiments'
ops = central / '.research-local/autonomous-20261205'
state_path = ops / 'dynamic-headroom-queue-state.json'
assert not state_path.exists()
source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
state = dict(status='running', source=source, predeclared_observers=['l1-log', 'exponent-only', 'energy-log'], predeclared_tolerance_bits=[4,5], scope='six ordinary C512 convolutions; two reused256px latent conditions', jobs=[])
jobs = [(128, 0, 'l1-log', 4)]
jobs += [(256, condition, 'fixed', 5) for condition in (0,1)]
jobs += [(256, condition, observer, p) for condition in (0,1) for observer in state['predeclared_observers'] for p in (4,5)]
for size, condition, observer, p in jobs:
    assert shutil.disk_usage('/mnt/c').free > 4 * 1024**3
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip() == source
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo)
    suffix = '' if condition == 0 else '-condition1'
    destination = f'cpu-sana-dynamic-{observer}-p{p}-{size}{suffix}-20261206'
    reference = f'results/cpu-sana-reference{size}{suffix}-20261206/report.json'
    arguments = ['--reference', reference, '--batch-proof', 'results/producer-batch-source-stats-full48-20261206/report.json', '--scope', 'results/supported-winograd-schedules-20261206/report.json', '--regions-per-batch', '16', '--observer', observer, '--tolerance-bits', str(p), '--output', 'results/' + destination]
    if observer == 'fixed':
        arguments.extend(['--previous', f'results/cpu-sana-h6-quality{size}{suffix}-20261206/report.json'])
    command = ['systemd-run', '--user', '--quiet', '--scope', '-p', 'MemoryMax=1800M', '-p', 'MemorySwapMax=0', '-p', 'CPUQuota=200%', 'env', 'HF_HUB_OFFLINE=1', 'HF_DATASETS_OFFLINE=1', 'OPENBLAS_NUM_THREADS=2', 'OMP_NUM_THREADS=2', '.venv/bin/python', 'scripts/probe_cpu_sana_quantization.py', *arguments]
    log = ops / f'dynamic-headroom-{observer}-p{p}-{size}{suffix}.log'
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
