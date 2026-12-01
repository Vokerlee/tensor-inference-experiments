#!/usr/bin/env python3
"""Verify packed-cache video fidelity and geometry-derived owned capacities."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from packed_history_audit import compare, compare_receivers
from engine_version_replay import compare as compare_engines
from report_headroom_temporal import validate_reference, verify_source
from report_source_codec import case_arrays, load_archives
from report_winograd import write_table


def generate(archive, reference_archives, capture_archive, pairs, output, *, receiver_only=False, engine_only=False):
    if receiver_only and engine_only:
        raise ValueError('choose one isolated implementation comparison')
    current, _, _ = load_archives([archive])
    documents, attachments, provenance = load_archives([archive, *reference_archives, capture_archive])
    lookup = {name: report for name, _, report in documents}
    if len(lookup) != len(documents):
        raise ValueError('unique archived campaign names required')
    captures = [(name, entry, report) for name, entry, report in documents
                if report.get('kind') == 'wan-real-video-causal-capture']
    if len(captures) != 1:
        raise ValueError('one native video capture required')
    capture_name, capture_entry, capture = captures[0]
    root = Path(__file__).resolve().parents[1]
    verify_source(capture, root)
    baseline = attachments[f'{capture_name}/baseline.npz']
    if hashlib.sha256(baseline.read_bytes()).hexdigest() != capture['baseline']['sha256']:
        raise ValueError('native baseline container changed')
    with np.load(baseline, allow_pickle=False) as data:
        native = data['raw'].copy()
    layers = sorted({row['layer'] for row in capture['calls']
                     if row['temporal_candidate'] and row['layer'].endswith(('.conv1', '.conv2'))})
    actual_names = {name for name, _, _ in current}
    if len(pairs) != len(actual_names) or {pair[0] for pair in pairs} != actual_names:
        raise ValueError('every packed-history campaign needs one explicit matched control')
    results, rows, calls = [], [], []
    for name, control in pairs:
        report, reference = lookup[name], lookup[control]
        for document in (report, reference):
            verify_source(document, root)
            validate_reference(document, capture, capture_entry)
        current_arrays = {case['case']: case_arrays(case, attachments, native) for case in report['cases']}
        reference_arrays = {case['case']: case_arrays(case, attachments, native) for case in reference['cases']}
        if engine_only:
            contrasts = compare_engines(report, reference, current_arrays, reference_arrays)
        else:
            comparator = compare_receivers if receiver_only else compare
            contrasts = comparator(report, reference, current_arrays, reference_arrays, layers, capture)
        results.append({'campaign': name, 'reference': control, 'cases': contrasts})
        for case in report['cases']:
            rows.append({'campaign': name, 'case': case['case'], 'encoded_layers': len(layers),
                         'cache_bits': report['settings'].get('cache_bits', 8),
                         'packed_cache_receiver': report['settings'].get('packed_cache_receiver', False),
                         'integer_partial_vectors': sum(row['integer_partial_vectors'] for row in case['calls']),
                         'source_values_max_observed': sum(row['source_values_max_observed'] for row in case['calls']),
                         'source_payload_bytes': sum(row['source_payload_bytes'] for row in case['calls']),
                         **{key: value for key, value in case['encoded_history_state'].items() if key != 'layers'},
                         'psnr_vs_native': case['image_vs_original']['psnr_unit_range']})
        calls.extend({'campaign': name, 'case': contrast['case'], **row}
                     for contrast in contrasts for row in contrast['owned_state'])
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / 'cases.csv', rows)
    write_table(output / 'owned-state.csv', calls)
    summary = {'schema': 1, 'receiver_only': receiver_only, 'engine_only': engine_only, 'comparisons': results, 'archive_provenance': provenance, 'limitations': [
        'Actual packed code/header capacities and unchanged current source9 observations are independently geometry-derived',
        'Native graph geometry and receiving/matrix work consistency are audited; lossy state may change selected paths',
        ('Complete raw/images bytes and all arithmetic/precision/receiving counters must match the expanded control' if receiver_only or engine_only else
         'Raw/images metrics are recomputed from full arrays; uncached first-frame bytes must match the source9 control'),
        'This audit requires all retained frames to use the requested width; endpoint source9 fallback is rejected',
        'Temporary INT8/continuation carriers are reported separately; direct packed native receiving requires none',
        'Observed cache boundary sums exclude current frames, all workspaces, weights, outputs and unseen peaks',
        'History payload extent is not repeated SRAM traffic; CUDA execution is not chip latency or energy',
        'Two resized clips establish numerical feasibility, not generative task quality or research novelty']}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({'matched_replays': len(results), 'audited_cases': sum(len(row['cases']) for row in results),
                      'independent_encoded_call_ledgers': len(calls)}), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--reference-archive', type=Path, action='append', required=True)
    parser.add_argument('--capture-archive', type=Path, required=True)
    parser.add_argument('--pair', action='append', required=True, metavar='CURRENT=REFERENCE')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--engine-only', action='store_true', help='require identical source9 controls across native engine revisions')
    mode.add_argument('--receiver-only', action='store_true', help='require byte-identical packed-vs-expanded receiving')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    pairs = [value.split('=') for value in args.pair]
    if any(len(pair) != 2 or not all(pair) for pair in pairs):
        parser.error('each pair must specify CURRENT=REFERENCE')
    generate(args.archive, args.reference_archive, args.capture_archive, pairs, args.output, receiver_only=args.receiver_only, engine_only=args.engine_only)


if __name__ == '__main__':
    main()
