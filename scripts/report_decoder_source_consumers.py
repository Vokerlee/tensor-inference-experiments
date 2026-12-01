#!/usr/bin/env python3
"""Audit archived source traces and match their independent decoder geometry."""

import argparse
import json
from pathlib import Path

from decoder_source_audit import audit
from report_headroom_temporal import verify_source
from report_source_codec import load_archives
from report_winograd import write_table


def generate(archives, output):
    documents, _, provenance = load_archives(archives)
    geometry = {entry['source_sha256']: record for _, entry, record in documents if 'geometry' in record}
    rows, sources = [], []
    root = Path(__file__).resolve().parents[1]
    for campaign, _, record in documents:
        if record.get('kind') != 'decoder-source-consumer-profile':
            continue
        verify_source(record, root)
        reference = geometry[record['geometry_reference']['sha256']]
        if (reference['model'] != record['model'] or reference['latent_shape'] != record['latent_shape']
                or reference['checkpoint']['revision'] != record['checkpoint']['revision']
                or reference['checkpoint']['config_sha256'] != record['checkpoint']['config_sha256']):
            raise ValueError('source trace and geometry identities differ')
        calls = reference['geometry']['convolution_calls']
        actual = [(row['name'], row['input']['shape'], row['output'][0]['shape']) for row in record['calls']]
        expected = [(row['name'], row['input_shape'], row['output_shape']) for row in calls]
        if actual != expected:
            raise ValueError('all convolution calls must match the independent geometry')
        summary, details = audit(record)
        count = reference['geometry']['matrix_and_convolution_macs']
        exclusive = {call for source in details if source['convolution_exclusive_producer_storage'] for call in source['candidate_calls']}
        nonresize = {call for source in details if source['convolution_exclusive_producer_storage']
                     and 'upsample' not in source['producer_operation'] for call in source['candidate_calls']}
        closed = {call for source in details if source['copy_path_closed_without_unobserved_leaves'] for call in source['candidate_calls']}
        rows.append({'campaign': campaign, 'model': record['model'], **summary,
                     'literal_options_complete': all('operator_options' in event for event in record['events']),
                     'all_convolution_calls_match': True, 'decoder_matrix_convolution_macs': count,
                     'exclusive_source_convolution_macs': sum(calls[i]['macs'] for i in exclusive),
                     'exclusive_without_resize_convolution_macs': sum(calls[i]['macs'] for i in nonresize),
                     'fully_observed_copy_path_convolution_macs': sum(calls[i]['macs'] for i in closed)})
        sources.extend({'campaign': campaign, 'model': record['model'], **row} for row in details)
    if not rows:
        raise ValueError('at least one complete source trace required')
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / 'models.csv', rows)
    write_table(output / 'sources.csv', sources)
    summary = {'schema': 1, 'source_traces': len(rows), 'models': sorted({row['model'] for row in rows}),
               'archive_provenance': provenance, 'limitations': [
                   'Logical source-storage sums are not peak resident memory or physical traffic',
                   'A copy-only path is only a candidate: whole-cell layout and encoded execution still require validation',
                   'Unobserved copy leaves may be hidden persistent state; they are not silently assumed dead',
                   'Copy metadata absent in older traces limits their classification; preserve those traces as recorded',
                   'Known fused layout, causal assembly and cache refresh must be strong comparison baselines',
                   'MAC shares are decoder-only geometry, not complete-pipeline energy or target-chip cycles']}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    generate(args.archive, args.output)


if __name__ == '__main__':
    main()
