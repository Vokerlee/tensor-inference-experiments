"""Summarize complete decoder controls without claiming hardware energy."""
import json
from pathlib import Path

root = Path.cwd()
results = root / 'results'
rows = []
for source in sorted(results.glob('cpu-sana-h*-quality*-20261206/report.json')):
    report = json.loads(source.read_text())
    if report['status'] != 'complete':
        continue
    original, raw, producer = report['cases']
    assert [c['mode'] for c in report['cases']] == ['original', 'raw-post8', 'producer-pre8']
    source_rows = []
    for layer in producer['layers']:
        changed = right = energy = error = 0
        for batch in layer['source_batches']:
            for stripe in batch['stripes']:
                rec = stripe['statistics']['reconciliation']
                changed += rec['source_values_changed_by_alignment']
                right += rec['source_positions_requiring_right_shift']
                energy += rec.get('encoded_source_energy', 0)
                error += rec.get('encoded_source_alignment_sse', 0)
        source_rows.append(dict(layer=layer['layer'], issued_vectors=layer['work']['issued_vectors'], source_values_changed=changed, right_shifted_cells=right, encoded_source_alignment_relative_l2=(error / energy)**0.5 if energy else None))
    rows.append(dict(report=str(source.relative_to(root)), crop=report['crop'], headroom=report['settings']['headroom'], raw_output_identity=raw['output_identity'], raw_quality=raw['quality'], raw_vectors=raw['issued_vectors'], producer_output_identity=producer['output_identity'], producer_quality=producer['quality'], producer_vectors=producer['issued_vectors'], relative_vectors_to_raw=producer['issued_vectors']/raw['issued_vectors'], layers=source_rows, maximum_rss_kib=report['maximum_rss_kib']))
assert len(rows) == 14, len(rows)
for row in rows:
    peers = [r for r in rows if r['crop'] == row['crop']]
    assert all(r['raw_output_identity'] == row['raw_output_identity'] and r['raw_quality'] == row['raw_quality'] and r['raw_vectors'] == row['raw_vectors'] for r in peers)
    base = next((r for r in peers if r['headroom'] == 6), None)
    if base is not None:
        row['vector_reduction_from_h6'] = 1 - row['producer_vectors']/base['producer_vectors']
        row['raw_mse_ratio_to_h6'] = row['producer_quality']['raw_mse']/base['producer_quality']['raw_mse']
        row['image_mse_ratio_to_h6'] = row['producer_quality']['image_mse']/base['producer_quality']['image_mse']
high = [r for r in rows if r['crop']['index'] == 0 and r['crop']['latent_size'] == 8 and r['headroom'] in (5,6)]
assert len(high) == 2 and high[0]['producer_output_identity'] == high[1]['producer_output_identity']
summary = dict(status='complete', rows=rows, limitations=['Fourteen fixed controls on two reused latent conditions and two resolutions; not independent prompts, FID or whole-generation quality.', 'All source diagnostics are offline observations. Logical matrix-vector reductions are not target cycles or energy.', 'Non-monotone final error does not by itself identify contraction or cancellation; paired local/propagated measurements are still needed.'])
print(json.dumps(summary, indent=2))
