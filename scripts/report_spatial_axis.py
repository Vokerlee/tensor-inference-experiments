#!/usr/bin/env python3
"""Independently verify complete spatial-axis decoder outputs and work ledgers."""

import argparse
import hashlib
import json
from math import ceil
from pathlib import Path

import numpy as np

from archive_selective_reference_evidence import attachment_paths
from report_headroom_temporal import verify_source
from report_shared_source import image_conversion
from report_source_codec import load_archives
from report_temporal_paths import exact_contrast
from report_winograd import decoder_rows, write_table


POLICIES = {
    'factored-auto': ('factored', 8, False), 'factored-direct': ('factored', 8, True),
    'five-auto': ('two-tap', 8, False), 'five-direct': ('two-tap', 8, True),
    'hybrid-auto8': ('hybrid', 8, False), 'hybrid-auto7': ('hybrid', 7, False),
    'hybrid-auto6': ('hybrid', 6, False), 'four-auto7': ('full-f2', 7, False),
    'four-auto6': ('full-f2', 6, False),
}


def audit_calls(report, case):
    if case['case'] == 'original':
        if case['calls']:
            raise ValueError('native reference contains changed calls')
        return []
    algorithm, minimum, forced = POLICIES[case['case']]
    expected = {(index, name) for index in range(report['settings']['count']) for name in report['eligible_layers']}
    seen, rows = set(), []
    for call in case['calls']:
        key = call['input_index'], call['layer']
        if key not in expected or key in seen:
            raise ValueError('duplicate or unexpected changed call')
        seen.add(key)
        batch, channels, input_height, input_width = call['input_shape']
        out_batch, outputs, height, width = call['output_shape']
        groups, windows = ceil(3 * channels / 256), ceil(outputs / 128)
        pairs, tails = batch * (height // 2) * width, batch * (height % 2) * width
        all_groups = (pairs + tails) * groups * windows
        geometry = {'axis_direct_geometric_partial_vectors': (6 * pairs + 3 * tails) * groups * windows,
                    'unsplit_im2col_geometric_partial_vectors': batch * height * width * ceil(9 * channels / 256) * windows,
                    'source_values_max_observed': (4 * pairs + 3 * tails) * 3 * channels,
                    'source_plan_row_k_groups': pairs * groups if algorithm in ('two-tap', 'hybrid', 'factored') else 0}
        if (batch != out_batch or input_height - height not in (0, 2) or input_width - width != input_height - height
                or call['K'] != 256 or call['N'] != 128 or call['axis'] != 'vertical'
                or call['k_order'] != 'horizontal-tap-channel' or call['algorithm'] != algorithm
                or call['minimum_bits'] != minimum or call['force_direct'] != forced
                or any(call.get(name) != value for name, value in geometry.items())):
            raise ValueError('spatial interface, source or geometry count changed')
        if ('post_scale_scalar_multiplications' in call
                and call['post_scale_scalar_multiplications'] != batch * height * width * outputs * groups):
            raise ValueError('post-block weight-scale operation count changed')
        counts = call['algorithm_row_k_n_groups']
        if (set(counts) != {'four', 'five', 'direct'} or min(counts.values()) < 0
                or sum(counts.values()) != all_groups
                or call['fast_rows_k_n_groups'] != counts['four'] + counts['five']
                or call['direct_rows_k_n_groups'] != counts['direct']
                or not 0 <= call['integer_partial_vectors'] <= geometry['axis_direct_geometric_partial_vectors']
                or (forced and counts['direct'] != all_groups)
                or (algorithm == 'two-tap' and counts['four']) or (algorithm == 'full-f2' and counts['five'])):
            raise ValueError('spatial algorithm coverage or product work changed')
        if algorithm in ('full-f2', 'hybrid'):
            precision = call['selected_precision_row_k_n_groups']
            if (sum(precision.values()) != all_groups or min(precision.values()) < 0
                    or (not forced and counts['four'] != all_groups - precision['8-direct'])):
                raise ValueError('spatial precision selection coverage changed')
        if algorithm == 'factored' and not 0 <= call['factored_four_rows_k_n_groups'] <= counts['four']:
            raise ValueError('factored transform row coverage changed')
        if algorithm in ('two-tap', 'factored'):
            if not call['integer_partial_vectors'] <= call['direct_reuse_partial_vectors'] <= geometry['axis_direct_geometric_partial_vectors']:
                raise ValueError('spatial direct-reuse work changed')
            if forced and call['integer_partial_vectors'] != call['direct_reuse_partial_vectors']:
                raise ValueError('forced direct count changed')
        rows.append({'input_index': call['input_index'], 'layer': call['layer'],
                     'algorithm': algorithm, 'minimum_bits': minimum,
                     'integer_partial_vectors': call['integer_partial_vectors'], **counts, **geometry})
    if seen != expected:
        raise ValueError('incomplete changed-layer/input coverage')
    return rows


def generate(archive, reference_archives, output):
    current, _, _ = load_archives([archive])
    _, attachments, provenance = load_archives([*reference_archives, archive])
    cases, inputs, calls, contrasts = [], [], [], []
    root = Path(__file__).resolve().parents[1]
    evidence = []
    for directory in [*reference_archives, archive]:
        meta = json.loads((directory / 'evidence.json').read_text())
        mapping = attachment_paths(directory)
        evidence.extend((row, mapping[row['source']]) for row in meta['files'])
    for campaign, _, report in current:
        if report['kind'] != 'sana-guarded-spatial-axis-decoder':
            raise ValueError('complete spatial-axis campaign required')
        verify_source(report, root)
        captures = {path for row, path in evidence if row['sha256'] == report['input_sha256']}
        if len(captures) != 1:
            raise ValueError('byte-exact captured input container required')
        with np.load(next(iter(captures)), allow_pickle=False) as captured:
            reference = captured['raw'][:report['settings']['count']].copy()
        arrays, entries = {}, {}
        for case in report['cases']:
            if case['status'] != 'complete':
                raise ValueError('incomplete case cannot enter the complete audit')
            if case['case'] in entries:
                raise ValueError('duplicate case')
            entries[case['case']] = case
            calls.extend({'campaign': campaign, 'case': case['case'], **row} for row in audit_calls(report, case))
            with np.load(attachments[case['arrays'].removeprefix('results/')], allow_pickle=False) as joined:
                data = {key: joined[key].copy() for key in ('raw', 'images')}
            if not np.array_equal(image_conversion(data['raw']), data['images']):
                raise ValueError('BF16 image conversion changed')
            for item in case['per_input']:
                with np.load(attachments[item['arrays'].removeprefix('results/')], allow_pickle=False) as single:
                    for key in data:
                        if single[key].tobytes() != data[key][item['index']:item['index'] + 1].tobytes():
                            raise ValueError('durable per-input bytes differ from aggregate')
            if case['case'] == 'original' and data['raw'].tobytes() != reference.tobytes():
                raise ValueError('native reference differs from capture')
            arrays[case['case']] = data
        if 'original' not in arrays:
            raise ValueError('native reference required')
        for first, second in [('factored-auto', 'factored-direct'), ('factored-auto', 'five-direct'), ('five-auto', 'five-direct'), ('hybrid-auto7', 'four-auto7'), ('hybrid-auto6', 'four-auto6')]:
            if first not in arrays or second not in arrays:
                continue
            contrasts.extend(exact_contrast(arrays[first], arrays[second], campaign=campaign,
                                            reference=second, case=first, purpose='matched-spatial-path'))
            if first.startswith('hybrid'):
                for a, b in zip(entries[first]['calls'], entries[second]['calls']):
                    if (a['selected_precision_row_k_n_groups'] != b['selected_precision_row_k_n_groups']
                            or a['integer_partial_vectors'] > b['integer_partial_vectors']):
                        raise ValueError('hybrid changed original precision or increased work')
        rows, per_input, _ = decoder_rows(report, campaign, attachments)
        cases.extend(rows)
        inputs.extend(per_input)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in [('cases', cases), ('inputs', inputs), ('calls', calls), ('contrasts', contrasts)]:
        write_table(output / f'{name}.csv', rows)
    summary = {'campaigns': len(current), 'complete_cases': len(cases), 'per_input_metrics': len(inputs),
               'call_ledgers': len(calls), 'exact_array_contrasts': len(contrasts), 'archive_provenance': provenance,
               'limitations': ['Complete arrays and geometry/source checks do not certify every intermediate activation',
                               'Missing matched four-product cases are not silently treated as full hybrid identity witnesses',
                               'Pixel fidelity is not task/perceptual population quality',
                               'Interface capacities and work counts are not target timing, traffic or energy']}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--reference-archive', type=Path, action='append', default=[])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    generate(args.archive, args.reference_archive, args.output)


if __name__ == '__main__':
    main()
