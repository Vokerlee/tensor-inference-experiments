"""Execute predeclared decoder cases and audits with a live host-space guard."""

import json
from pathlib import Path
import shutil
import subprocess
import time

central = Path.cwd()
repo = central / 'code/tensor-inference-experiments'
ops = central / '.research-local/autonomous-20261205'
statepath = ops / 'normalized-decoder-queue-state.json'
assert not statepath.exists()
source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
state = dict(status='running', source=source, jobs=[],
             predeclared_scope='ordinary-full-k',
             predeclared_modes=['original', 'raw-post8', 'zero-point8', 'adaptive9-s4',
                                'adaptive9-s8', 'range-carry-s4-g1', 'normalized8',
                                'normalized9-s4', 'normalized9-s8'])
for suffix in ('128', '256', '256-condition1'):
    size = suffix.split('-')[0]
    cond = '-condition1' if 'condition1' in suffix else ''
    name = f'cpu-sana-normalized-{suffix}-20261207'
    for audit in (False, True):
        assert shutil.disk_usage('/mnt/c').free > 4 * 1024**3
        assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo)
        assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip() == source
        jobname = name + ('-audit' if audit else '')
        unit = 'phd-' + jobname
        command = ['systemd-run', '--user', '--quiet', '--scope', '--unit=' + unit,
                   '-p', 'MemoryMax=' + ('1000M' if audit else '1800M'),
                   '-p', 'MemorySwapMax=0', '-p', 'CPUQuota=200%',
                   'env', 'HF_HUB_OFFLINE=1', 'HF_DATASETS_OFFLINE=1',
                   'OPENBLAS_NUM_THREADS=2', 'OMP_NUM_THREADS=2', '.venv/bin/python']
        if audit:
            command += ['scripts/audit_cpu_sana_post_controls.py', '--source',
                        'results/' + name + '/report.json', '--output', 'results/' + jobname]
        else:
            command += ['scripts/probe_cpu_sana_post_controls.py', '--baseline',
                        f'results/cpu-sana-h1-quality{size}{cond}-20261206/report.json',
                        '--record-rows', '--degree-limits', '4', '8', '--range-policies',
                        'range-carry-s4-g1', '--operator-scope', 'ordinary-full-k',
                        '--normalized-policies', 'normalized8', 'normalized9-s4', 'normalized9-s8',
                        '--previous-controls', f'results/cpu-sana-ordinary12-{suffix}-20261207/report.json',
                        '--output', 'results/' + name]
        log = ops / (jobname + '.log')
        item = dict(status='running', command=command, started=time.time(),
                    log=log.name, output='results/' + jobname,
                    minimum_windows_free_bytes=shutil.disk_usage('/mnt/c').free)
        state['jobs'].append(item)
        statepath.write_text(json.dumps(state, indent=2) + '\n')
        with log.open('wb') as stream:
            process = subprocess.Popen(command, cwd=repo, stdout=stream, stderr=subprocess.STDOUT)
            while process.poll() is None:
                free = shutil.disk_usage('/mnt/c').free
                item['minimum_windows_free_bytes'] = min(item['minimum_windows_free_bytes'], free)
                if free < 4 * 1024**3:
                    item['disk_guard_stopped_own_scope'] = True
                    subprocess.run(['systemctl', '--user', 'stop', unit + '.scope'], check=False)
                    break
                time.sleep(2)
            returncode = process.wait()
        item.update(status='complete' if returncode == 0 else 'failed',
                    returncode=returncode, finished=time.time())
        if returncode == 0:
            record = json.loads((repo / item['output'] / 'report.json').read_text())
            assert record['status'] == 'complete'
            item['maximum_rss_kib'] = record['maximum_rss_kib']
        statepath.write_text(json.dumps(state, indent=2) + '\n')
        print(json.dumps(item), flush=True)
        if returncode:
            state['status'] = 'failed'
            statepath.write_text(json.dumps(state, indent=2) + '\n')
            raise SystemExit(returncode)
state['status'] = 'complete'
statepath.write_text(json.dumps(state, indent=2) + '\n')
