"""Summarize only additional-source-alignment coverage, never neural quality."""
import json
from pathlib import Path

root = Path.cwd()
rows = []
for version, directory in [('l1-only', 'l1-alignment-20261206'), ('l1-plus-peak', 'l1-alignment-v2-20261206')]:
    report = json.loads((root / 'results' / directory / 'report.json').read_text())
    assert report['status'] == 'complete'
    for capture in (0, 1, None):
        operators = [o for o in report['operators'] if capture is None or o['capture'] == capture]
        for mode in report['modes']:
            for p in report['tolerance_bits']:
                values = [s for o in operators for s in o['selections'] if s['mode'] == mode and s['tolerance_bits'] == p]
                eligible = sum(s['eligible_windows'] for s in values)
                unavailable = sum(s['unavailable_windows'] for s in values)
                selected = sum(s['eligible_source_vectors'] for s in values)
                baseline = sum(s['same_eligible_h6_vectors'] for s in values)
                error = sum(s['eligible_alignment_sse'] for s in values)
                energy = sum(s['eligible_encoded_source_energy'] for s in values)
                rows.append(dict(version=version, capture=capture, mode=mode, tolerance_bits=p, eligible_windows=eligible, unavailable_windows=unavailable, source_vectors=selected, same_eligible_h6_vectors=baseline, reduction_from_eligible_h6=1-selected/baseline if baseline else None, alignment_relative_l2=(error/energy)**0.5 if energy else None))
for row in rows:
    if row['version'] == 'l1-plus-peak' and row['mode'] != 'l1-log':
        old = next(r for r in rows if r['version'] == 'l1-only' and all(r[k] == row[k] for k in ('capture','mode','tolerance_bits')))
        assert all(old[k] == v for k,v in row.items() if k != 'version')
print(json.dumps(dict(status='complete',rows=rows,limitations=['Additional alignment relative to already encoded sources only; initial quantization and final network error excluded.', 'Unweighted source-vector counts from48 old sampled operators, not panel-weighted physical traffic or target energy.', 'The L1-only ablation and the combined known-peak bound are distinct preserved executed revisions.']),indent=2))
