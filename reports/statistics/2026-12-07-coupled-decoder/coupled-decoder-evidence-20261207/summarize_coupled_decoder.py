"""Summarize declared policies without fitting a new decoder policy."""
import hashlib
import json
from pathlib import Path

CENTRAL = Path(__file__).resolve().parents[2]
ROOT = CENTRAL / 'code/tensor-inference-experiments'
SUFFIXES = ('128', '256', '256-condition1')
WORK = ('issued_vectors', 'padded_vector_correction_steps', 'rhs_row_read_bytes',
        'offset_correction_vectors', 'offset_padded_components',
        'offset_once_per_context_sum_read_bytes', 'offset_uncached_sum_read_bytes',
        'correction_vectors', 'once_per_context_weight_sum_read_bytes',
        'actual_encoding_values', 'current_range_values', 'source_header_logical_bytes',
        'source_sparse_count_and_entry_bytes')


def load(relative):
    path = ROOT / relative
    data = json.loads(path.read_text())
    assert data['status'] == 'complete'
    return data, dict(path=relative, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def summarize(suffix):
    report, identity = load(f'results/cpu-sana-coupled-{suffix}-20261207/report.json')
    audit, audit_id = load(f'results/cpu-sana-coupled-audit-{suffix}-20261207/report.json')
    result = dict(source=identity, audit=audit_id, maximum_rss_kib=report['maximum_rss_kib'],
                  audited={k: audit[k] for k in ('output_words_checked', 'logical_rows_checked', 'source_trace_rows_checked')}, cases=[])
    for case in report['cases'][1:]:
        work = {key: sum(layer['work'].get(key, 0) for layer in case['layers']) for key in WORK}
        lazy = dict.fromkeys(('fine', 'coarse', 'extra'), 0)
        selection = dict.fromkeys(('active_rows', 'gain_eligible_rows', 'refined_rows', 'sparse_high_entries'), 0)
        for layer in case['layers']:
            for batch in layer['source_batches']:
                for stripe in batch['stripes']:
                    if case['mode'].startswith('range-carry-'):
                        stats = stripe['selection']
                        for key in lazy:
                            lazy[key] += stats[f'proposed_lazy_{key}_encoding_values']
                        for key in selection:
                            selection[key] += stats[key]
        sums = max((layer['work'].get('peak_prepared_weight_sum_padded_bytes', 0) for layer in case['layers']), default=0)
        result['cases'].append(dict(mode=case['mode'], quality=case['quality'], output_identity=case['output_identity'], work=work,
                                    peak_prepared_weight_sum_padded_bytes=sums,
                                    proposed_lazy_encoding_values=lazy, source_selection=selection))
    cases = {case['mode']: case for case in result['cases']}
    s8 = cases['adaptive9-s8']['work']['padded_vector_correction_steps']
    result['conditional_comparisons'] = []
    for mode in ('range-carry-s4-g1', 'range-carry-s8-g1', 'range-carry-s8-g1.5'):
        work = cases[mode]['work']
        saved = s8 - work['padded_vector_correction_steps']
        result['conditional_comparisons'].append(dict(mode=mode,
            sparse_step_reduction_fraction_vs_s8=saved/s8,
            offset_energy_to_sparse_step_energy_break_even=saved/work['offset_correction_vectors'],
            qualifier='Only variable sparse/offset correction work; frontend, sums, state, ports and physical energy are not included. Negative ratio means no nonnegative offset unit cost wins this partial comparison.'))
    return result


def main():
    output = dict(status='complete', conditions=[summarize(s) for s in SUFFIXES],
                  scope='Three complete cropped decoder forwards per proposed policy; six ordinary C512 convolutions modified; prior original/raw/ZP8/S8 controls replayed and bound. Not a new generated prompt, FID or chip energy measurement.')
    path = CENTRAL / '.research-local/autonomous-20261205/coupled-decoder-summary.json'
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
