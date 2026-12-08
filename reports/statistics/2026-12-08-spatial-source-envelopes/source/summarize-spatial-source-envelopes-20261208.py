"""Small review tables; all call and scenario records remain in full profile."""

import hashlib
import json
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance

root = Path.cwd()
parent = root / 'results/spatial-source-envelopes-20261208/report.json'
document = json.loads(parent.read_text())
assert document['status'] == 'complete'
rows = []
for case in document['cases']:
    records = case['records']
    total = {field: sum(row[field] for row in records) for field in
             ('source_values','retained_rows','dense_matrix_vector_issues',
              'retained_matrix_vector_issues','inverse_add_uops','packed_source_bytes',
              'source_transform_adds','integer_square_values')}
    total['cold_queries'] = sum(row['queries']['cold'] for row in records)
    total['last_queries'] = sum(row['queries']['last'] for row in records)
    selected = []
    for scenario in case['scenarios']:
        contract = scenario['contract']
        if contract['source_bytes'] != 256 or contract['inverse_lanes'] not in (0, 4) or contract['fixed_bits'] != 6:
            continue
        if (contract['predictor'], contract['query_units']) not in (('cold',0),('cold',1),('last',1),('last',4)):
            continue
        selected.append(scenario)
    rows.append(dict(case=case['case'], totals=total, metrics=case['inherited_metrics'], selected=selected))
    print(case['case'], 'METRICS', case['inherited_metrics'], 'TOTALS', total, flush=True)
    for item in selected:
        if item['contract']['inverse_lanes'] == 4:
            before, after = item['totals']['dense'], item['totals']['candidate']
            print(item['contract'], 'demands', before, after,
                  'candidate/dense', after / before, 'stage ratios',
                  {key: value['candidate']/value['dense'] for key,value in item['stages'].items()}, flush=True)
output = root / 'results/spatial-source-envelopes-summary-20261208'
output.mkdir(exist_ok=False)
save_report(output/'report.json', dict(status='complete',
    **source_provenance(root, ('experiment_evidence.py','array_evidence_audit.py')),
    prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    parent=dict(path=str(parent.relative_to(root)),sha256=digest(parent)), cases=rows,
    scope='Selected complete scenario rows, no recomputed neural-network output, floor ratios are not speedups.'))
