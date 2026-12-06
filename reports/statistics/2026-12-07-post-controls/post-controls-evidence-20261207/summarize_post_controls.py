"""Summarize saved controls; no new model execution or fitted policy."""
import json
from pathlib import Path
root=Path.cwd()
records=[]
for suffix in ('128','256','256-condition1'):
    path=root/f'results/cpu-sana-post-controls-{suffix}-20261207/report.json'
    report=json.loads(path.read_text());assert report['status']=='complete'
    cases=[]
    for case in report['cases']:
        fields=('correction_vectors','padded_correction_components','uncached_weight_sum_read_bytes','once_per_context_weight_sum_read_bytes','sparse_correction_vectors','padded_vector_correction_steps','rhs_row_read_bytes','current_range_values','actual_encoding_values','source_header_logical_bytes','source_sparse_count_and_entry_bytes','peak_prepared_weight_sum_bytes')
        work={key:sum(layer['work'].get(key,0) for layer in case['layers']) for key in fields}
        vectors=case['issued_vectors']
        cases.append(dict(mode=case['mode'],quality=case['quality'],issued_vectors=vectors,work=work,nominal_array_output_interface_bytes=512*vectors,conditional_single_vector_lane_service_per_issued=(work['padded_vector_correction_steps']/vectors if vectors else None)))
    records.append(dict(report=str(path.relative_to(root)),maximum_rss_kib=report['maximum_rss_kib'],cases=cases))
proof=json.loads((root/'results/post-controls-batch-matched48-20261207/report.json').read_text());assert proof['status']=='complete'
audits=[json.loads((root/f'results/cpu-sana-post-controls-audit-{suffix}-20261207/report.json').read_text()) for suffix in ('128','256','256-condition1')]
print(json.dumps(dict(status='complete',decoder_runs=records,matched_proof=dict(source='results/post-controls-batch-matched48-20261207/report.json',output_words_checked=proof['output_words_checked'],legacy_transform_changed_words=sum(o['legacy_transform_changed_words'] for o in proof['operators']),operators_with_legacy_source_changes=sum(o['legacy_transform_changed_words']>0 for o in proof['operators']),maximum_rss_kib=proof['maximum_rss_kib']),quality_audits=dict(output_words_checked=sum(a['output_words_checked'] for a in audits),logical_rows_checked=sum(a['logical_rows_checked'] for a in audits)),limitations=['Nominal512B output per issuedN128 vector is the stated interface contract, not measured RESULT SRAM writes; inverse placement still matters.','A one-step-per-cycle correction-lane bound is hypothetical capacity analysis, not a measured hardware clock; final scaling, merges, ports and queue bursts add work.','Peak prepared weight-sum fields are added over serial layers as static inventory only, not simultaneous peak residency.','These are reused cropped development conditions, not original-resolution quality or task/FID validation.']),indent=2))
