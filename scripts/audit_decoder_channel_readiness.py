"""Verify channel-readiness cuts using a signature-indexed event worklist."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import heapq
import json
from pathlib import Path

from decoder_channel_readiness import Cut, PROTOCOL, data_inputs, describe, read_traces, sig


def adjacency(events):
    uses = defaultdict(list)
    writes = defaultdict(list)
    for event in events:
        for x in data_inputs(event):
            uses[sig(x)].append(event['id'])
        if event['mutable']:
            for x in event['inputs']:
                writes[x['storage']].append(event['id'])
    return uses, writes


def indexed(trace, call, dependencies):
    cut = Cut(trace, call)
    queue = []
    discovered = set()
    uses, writes = dependencies
    def schedule(key, since):
        for index in (*uses[key], *writes[key[0]]):
            if index >= since and index not in discovered:
                discovered.add(index)
                heapq.heappush(queue, index)
    for key in cut.active:
        schedule(key, call['end_event'])
    while queue:
        index = heapq.heappop(queue)
        event = trace['events'][index]
        cut.step(event)
        for output in event['outputs']:
            key = sig(output)
            if key in cut.active or key in cut.taint:
                schedule(key, index + 1)
    return describe(trace, call, cut)


def aggregate(cases, panel, size):
    counts = defaultdict(Counter)
    for case in cases:
        block = counts[case['model']]
        block['calls'] += 1
        block['macs'] += case['macs']
        categories = {e['kind'] for e in case['boundaries']}
        reductions = [e for e in case['boundaries'] if e['kind'] == 'reduction']
        if reductions:
            block['reduction_calls'] += 1
            block['reduction_macs'] += case['macs']
        if 'rejoin' in categories:
            block['rejoin_calls'] += 1
            block['rejoin_macs'] += case['macs']
        if any(e['channel_extent'] > panel for e in reductions):
            block['cross_panel_calls'] += 1
            block['cross_panel_macs'] += case['macs']
        if any(e['spatial_extent'] > 1 for e in reductions):
            block['cross_position_calls'] += 1
        if any(e['channel_extent'] * e['spatial_extent'] * size > 2**21 for e in reductions):
            block['explicit_group_over_2mib_calls'] += 1
        if categories & {'opaque', 'opaque-alias', 'mutation'}:
            block['unresolved_calls'] += 1
        if 'late-side' in categories:
            block['late_side_calls'] += 1
        if categories <= {'matrix'} and ('matrix' in categories or case['graph_outputs']):
            block['local_to_frontier_calls'] += 1
            block['local_to_frontier_macs'] += case['macs']
    return {name: dict(totals) for name, totals in sorted(counts.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    assert (args.directory / 'protocol.txt').read_text().strip() == sha256(raw).hexdigest()
    reports = []
    with (args.directory / 'cases.jsonl').open(encoding='utf-8') as records:
        for trace in read_traces(protocol):
            deps = adjacency(trace['events'])
            for call in trace['calls']:
                if call['candidate']:
                    case = json.loads(next(records))
                    assert case == indexed(trace, call, deps), (trace['model'], call['id'])
                    reports.append(case)
        assert next(records, None) is None
    joined = {row['model']: [entry for entry in row['boundaries'] if entry['kind'] in ('reduction','rejoin')]
              for row in reports if row['name'] == 'decoder.conv_in.conv' and row['model'] == 'ltx-video-097'}
    anchor = joined['ltx-video-097']
    assert any(e['event'] == 31 and e['axes'] == [4] and e['channel_extent'] == 1024 and e['spatial_extent'] == 1
               for e in anchor if e['kind'] == 'reduction')
    assert any(e['event'] == 34 and e['reductions'] == [31] for e in anchor if e['kind'] == 'rejoin')
    assert any(e['operation'] == 'aten.group_norm.default' and e['channel_extent'] == 16 and e['spatial_extent'] == 16384
               for row in reports if row['model'] == 'sdxl' for e in row['boundaries'] if e['kind'] == 'reduction')
    assert any(e['operation'] == 'aten.div.Tensor' and e['reductions'] for row in reports if row['model'] == 'wan22-ti2v'
               for e in row['boundaries'] if e['kind'] == 'rejoin')
    result = dict(cases=len(reports), summary=aggregate(reports, protocol['panel'], protocol['result_bytes_per_scalar']),
                  ltx_first_conv_anchor=anchor, protocol_sha256=sha256(raw).hexdigest())
    (args.directory / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f"Verified {len(reports)} convolution cuts and three graph anchors", flush=True)


if __name__ == '__main__':
    main()
