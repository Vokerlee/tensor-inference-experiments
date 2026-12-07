"""Preserve a complete pilot and an explicitly interrupted larger run."""

from collections import Counter
import hashlib
import gzip
import json
import os
from pathlib import Path
import shutil
import sys

CENTRAL = Path(__file__).resolve().parents[2]
ROOT = CENTRAL / 'code/tensor-inference-experiments'
OPS = CENTRAL / '.research-local/autonomous-20261205'
sys.path.insert(0, str(ROOT / 'scripts'))
from array_evidence_audit import digest
from archive_campaign_directories import create


def main():
    path = ROOT / 'results/cpu-sana-normalized-128-20261207/report.json'
    audit_path = ROOT / 'results/cpu-sana-normalized-128-20261207-audit/report.json'
    source, audit = [json.loads(p.read_text()) for p in (path, audit_path)]
    assert source['status'] == audit['status'] == 'complete'
    assert digest(path) == audit['source_sha256_report']
    old_path = ROOT / source['previous_controls']['report']
    assert digest(old_path) == source['previous_controls']['sha256']
    old = json.loads(old_path.read_text())
    cases = []
    for case in source['cases']:
        previous = next((c for c in old['cases'] if c['mode'] == case['mode']), None)
        if previous is not None:
            for key in ('output_identity', 'quality', 'issued_vectors'):
                assert case[key] == previous[key]
            assert [r['work'] for r in case['layers']] == [r['work'] for r in previous['layers']]
        total = Counter()
        for layer in case['layers']:
            # Keep peak fields per layer, never mislabel a sum of peaks as peak.
            total.update({key: value for key, value in layer['work'].items() if not key.startswith('peak_')})
        cases.append(dict(mode=case['mode'], quality=case['quality'], work=dict(total),
                          per_layer_peaks=[dict(layer=r['layer'], fields={k:v for k,v in r['work'].items() if k.startswith('peak_')}) for r in case['layers']],
                          output_identity=case['output_identity'], previous_control_actually_matched=previous is not None))
    queue = json.loads((OPS / 'normalized-decoder-queue-state.json').read_text())
    assert queue['status'] == 'failed' and queue['jobs'][-1]['disk_guard_stopped_own_scope']
    interrupted = ROOT / queue['jobs'][-1]['output']
    interrupted_path = interrupted / 'report.json'
    state = json.loads(interrupted_path.read_text())
    assert state['status'] == 'running' and state['phase'] == 'normalized9-s4'
    summary = dict(status='complete', scope='complete128 pilot and resource-interrupted256 run; no final256 adaptive result',
        source_report=str(path.relative_to(ROOT)), source_sha256_report=digest(path),
        audit_report=str(audit_path.relative_to(ROOT)), audit_sha256_report=digest(audit_path),
        cases=cases, independent_saved_evidence_checks={k:audit[k] for k in ('output_words_checked','logical_rows_checked','source_trace_rows_checked')},
        interrupted_run=dict(report=str(interrupted_path.relative_to(ROOT)), sha256=digest(interrupted_path),
            recorded_status=state['status'], recorded_phase=state['phase'], terminal_status='terminated by live host-space guard',
            completed_modes=[c['mode'] for c in state['cases'] if c['status']=='complete'],
            minimum_windows_free_bytes=queue['jobs'][-1]['minimum_windows_free_bytes'],
            final_adaptive_quality_available=False),
        limitations=['Only one reused128px development crop is complete; no256px adaptive conclusion, new prompt, full generation or hardware energy is established.',
                     'Saved-output/row audit is not an independent neural forward or source-code reconstruction.',
                     'Summed reference container bytes are visits, not memory peak or physical traffic. Old source encoders and correction costs differ.'])
    destination = ROOT / 'results/normalized-decoder-pilot-summary-20261207'
    destination.mkdir(exist_ok=False)
    (destination / 'report.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    shutil.copyfile(__file__, destination / Path(__file__).name)
    for name in ['run_normalized_decoder_queue.py','normalized-decoder-queue-state.json','normalized-decoder-queue.log','normalized-decoder-tests.log','cpu-sana-normalized-128-20261207.log','cpu-sana-normalized-128-20261207-audit.log','cpu-sana-normalized-256-20261207.log']:
        shutil.copyfile(OPS / name, destination / name)
    # The named scope has terminated. Its LAST report remains honestly running;
    # terminal failure is recorded separately, and attachments are now immutable.
    partial = destination / 'interrupted256'
    partial.mkdir()
    for p in interrupted.iterdir():
        if p.name == 'report.json':
            (partial / 'report.json.gz').write_bytes(gzip.compress(p.read_bytes(), mtime=0))
        elif p.suffix == '.npz':
            os.link(p, partial / p.name)
    hashes = {**source['source_sha256'], **audit['source_sha256']}
    snapshot = destination / 'source'
    snapshot.mkdir()
    for name, sha in hashes.items():
        p = ROOT / 'scripts' / name
        assert digest(p) == sha
        shutil.copyfile(p, snapshot / name)
    print(create(ROOT/'results',[path.parent,audit_path.parent,destination],
                 ROOT/'reports/statistics/2026-12-07-normalized-decoder-pilot',
                 supplements=[partial/'report.json.gz'],hardlink_files=True))
    print(json.dumps(summary['independent_saved_evidence_checks']))
    for case in cases:
        print(case['mode'],case['quality']['image_psnr_db'],case['work'].get('padded_vector_correction_steps',0))


if __name__ == '__main__':
    main()
