"""PRIVATE histogram-only lossless code-storage screen; no new model execution."""
from collections import Counter
import json
from math import ceil
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import source_provenance, save_report

root = Path.cwd()
source = root / 'results/packed-source-sparse-correction-gate-private-20261208/report.json'
parent = json.loads(source.read_text())
assert parent['status'] == 'complete'
out = root / 'results/source-escape-histogram-gate-private-20261208/report.json'
out.parent.mkdir(exist_ok=False)
report = dict(status='complete', **source_provenance(root, ['numpy_archive_prefix.py']), source_report_sha256=digest(source), rows=[], limitations=[
    'Known escape-symbol/literal coding, not a new codec or novelty claim. Metadata-only projection from existing exact A8 code degree histograms; no new tensor/weight/model access.',
    'An in-range q8 integer uses its b-bit signed code; the unused most-negative code is an escape, followed by its original8-bit literal. Thus old codes are recovered before ordinary array computation, with NO W-row correction. Count4B row header and32/64B aligned packets against compact RAW.',
    'Each ESC4 or ESC6 policy has its own RAW fallback. Joint per-row min across both formats cannot be recovered from marginal degree histograms and is NOT asserted.',
    'This has no implemented encoder/decoder/banking/descriptor schedule, no physical cache/array traffic or energy proof. The array still consumes256B and emits128FP32; only projected encoded source storage changes.',
])
for grid in ('current8', 'component8'):
    for bits in (4, 6):
        for alignment in (32, 64):
            total = Counter()
            layers = []
            for operator in parent['operators']:
                count = Counter()
                for family in operator['families']:
                    if family['source_grid'] != grid:
                        continue
                    width = family['width']
                    histogram = family['degree_histograms'][str(bits)]
                    assert sum(histogram) == family['rows']
                    # Every measured family is active; a nonzero row cannot be
                    # confused with an already free zero row in this scope.
                    assert histogram[0] == 0
                    for escapes, frequency in enumerate(histogram):
                        packet = ceil((ceil(width * bits / 8) + escapes + 4) / alignment) * alignment
                        selected = packet < width
                        count['source_rows'] += frequency
                        count['raw_bytes'] += frequency * width
                        count['stored_bytes'] += frequency * (packet if selected else width)
                        count['encoded_rows'] += frequency * selected
                        count['literal_bytes'] += frequency * escapes * selected
                count['bytes_saved'] = count['raw_bytes'] - count['stored_bytes']
                layers.append(dict(capture=operator['capture'], layer=operator['layer'], counts=dict(count)))
                total.update(count)
            item = dict(source_grid=grid, bits=bits, alignment=alignment, counts=dict(total), operators=layers)
            report['rows'].append(item)
            print('ESCAPE_STORAGE_GATE', grid, bits, alignment, dict(total), flush=True)
save_report(out, report)
