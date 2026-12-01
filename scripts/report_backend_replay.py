#!/usr/bin/env python3
"""Compare explicitly paired backend reports from immutable evidence archives."""

import argparse
import json
from pathlib import Path

from backend_replay import compare, load_arrays
from report_headroom_temporal import verify_source
from report_source_codec import load_archives


def generate(archives, pairs, output, *, comparator=compare, comparison_kind='backend'):
    reports, attachments, provenance = load_archives(archives)
    lookup = {name: report for name, _, report in reports}
    if len(lookup) != len(reports):
        raise ValueError('unique archived campaign names required')
    root = Path(__file__).resolve().parents[1]
    results = []
    for current, reference in pairs:
        first, second = lookup[current], lookup[reference]
        verify_source(first, root)
        verify_source(second, root)
        rows = comparator(first, second, load_arrays(first, attachments), load_arrays(second, attachments))
        results.append({'campaign': current, 'reference': reference, 'arrays': rows})
    document = {'schema': 1, 'comparison_kind': comparison_kind, 'comparisons': results, 'archive_provenance': provenance,
                'limitations': ['Run workload-specific native-capture, geometry and source-encoding audits separately',
                                'Exact complete outputs and aggregate counters do not certify every intermediate activation',
                                'Equivalent numerical backends do not imply target-chip timing or energy']}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(document, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'matched_replays': len(results), 'exact_arrays': sum(len(row['arrays']) for row in results)}))
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, action='append', required=True)
    parser.add_argument('--pair', action='append', required=True, metavar='CURRENT=REFERENCE')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    pairs = [value.split('=') for value in args.pair]
    if any(len(pair) != 2 or not all(pair) for pair in pairs):
        parser.error('each --pair must name CURRENT=REFERENCE')
    generate(args.archive, pairs, args.output)


if __name__ == '__main__':
    main()
