"""Replay saved layer records through the journal; no neural execution."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, default=Path.cwd())
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.repository.resolve()
    sys.path.insert(0, str(root / 'scripts'))
    from layer_progress_journal import LayerJournal, recover
    from array_evidence_audit import digest
    from experiment_evidence import source_provenance, save_report
    provenance = source_provenance(root, ['layer_progress_journal.py','experiment_evidence.py','array_evidence_audit.py'])
    source_path = root / args.source
    source = json.loads(source_path.read_text())
    assert source['status'] == 'complete'
    destination = (root / args.output).resolve()
    destination.relative_to(root / 'results')
    destination.mkdir(parents=True, exist_ok=False)
    records = []
    for case in source['cases']:
        if not case['layers']:
            continue
        stub = destination / 'checkpoint-stub.json'
        stub.write_text(json.dumps(dict(status='running',mode=case['mode'])))
        path = destination / 'in-progress-layers.log'
        journal = LayerJournal(path, stub, mode=case['mode'],layers=[r['layer'] for r in case['layers']])
        for row in case['layers']:
            journal.append(row)
        recovered = recover(path, stub)
        assert recovered.mode == case['mode'] and recovered.layers == tuple(case['layers'])
        assert recovered.incomplete_tail_bytes == 0
        assert journal.statistics['logical_journal_bytes'] == path.stat().st_size
        records.append(dict(mode=case['mode'],**journal.statistics,journal_sha256=digest(path),all_nested_records_recovered=True))
        stub.write_text(json.dumps(dict(status='complete',mode=case['mode'])))
        journal.retire()
        assert not path.exists()
        stub.unlink()
    save_report(destination / 'report.json',dict(status='complete',**provenance,
        source_report=str(source_path.relative_to(root)),source_sha256_report=digest(source_path),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),records=records,
        layer_records_checked=sum(r['completed_layer_records'] for r in records),
        logical_journal_bytes=sum(r['logical_journal_bytes'] for r in records),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        limitations=['Replays existing layer metadata and journal I/O only; checkpoint stubs are not new scientific reports or neural results.',
                     'No full growing-report rewrite or VHD/block/syscall allocation comparison is performed. Retirement is tested against changed checkpoint stubs, not proof of neural completion.']))
    print(json.dumps(dict(records=len(records),layers=sum(r['completed_layer_records'] for r in records),bytes=sum(r['logical_journal_bytes'] for r in records))))


if __name__ == '__main__':
    main()
