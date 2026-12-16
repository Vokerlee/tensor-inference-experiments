"""Replay late-scale exits with an indexed traversal and concrete graph anchors."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import heapq
import json
from pathlib import Path

from decoder_channel_readiness import data_inputs, sig
from decoder_late_scale import PROTOCOL, Walk, load


def graph_index(events):
    reads = defaultdict(set)
    writes = defaultdict(set)
    for event in events:
        for x in data_inputs(event):
            reads[sig(x)].add(event['id'])
        if event['mutable']:
            for x in event['inputs']:
                writes[x['storage']].add(event['id'])
    return reads, writes


def indexed(trace, entry, seed, index):
    reads, writes = index
    stepper = Walk(trace, entry, seed)
    queued, events = set(), []
    def append(key, after):
        for event in reads[key] | writes[key[0]]:
            if event > after and event not in queued:
                queued.add(event)
                heapq.heappush(events, event)
    for key in stepper.live:
        append(key, entry)
    while events:
        step_id = heapq.heappop(events)
        event = trace['events'][step_id]
        stepper.step(event)
        for y in event['outputs']:
            key = sig(y)
            if key in stepper.live:
                append(key, step_id)
    return stepper.result()


def anchors(rows):
    lookup = {(row['model'],row['start']):row for row in rows}
    for model, first, activation in (('ltx-video-097',34,47),('wan22-ti2v',10,14),('sdxl',2,3)):
        entry = lookup[model,first]
        e = next(row for row in entry['boundaries'] if row['event'] == activation)
        assert e['operation'] == 'aten.silu.default' and e['kind'] == 'nonlinear' and not e['homogeneous']
    sana = lookup['sana-sprint',37]
    m = next(row for row in sana['boundaries'] if row['event'] == 43)
    assert m['pointwise_conv'] and m['scale_per_input_position']
    assert m['input_shape'][1] == 1024 and m['output_shape'][1] == 8192
    assert any(42 in {entry[0] for entry in path[2] if entry[2]>1024 and entry[3]} for path in m['paths'])
    assert any(38 in path[1] for path in m['paths'])
    return [dict(model='sana-sprint',start=37,**m)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    frozen = PROTOCOL.read_bytes()
    settings = json.loads(frozen)
    assert (args.directory/'protocol.txt').read_text().strip()==sha256(frozen).hexdigest()
    rows = []
    counts = defaultdict(Counter)
    with (args.directory/'cases.jsonl').open(encoding='utf-8') as records:
        for trace,seeds in load(settings):
            deps = graph_index(trace['events'])
            for start,seed in sorted(seeds.items()):
                row = json.loads(next(records))
                reference = json.loads(json.dumps(indexed(trace,start,seed,deps)))
                assert row == reference, (trace['model'],start)
                totals = counts[row['model']]
                totals['starts'] += 1
                unique = Counter(boundary['kind'] for boundary in row['boundaries'])
                for name in unique:
                    totals[name + '_starts'] += 1
                if any(b.get('scale_per_input_position',False) for b in row['boundaries']):
                    totals['same_position_matrix_starts'] += 1
                for boundary in row['boundaries']:
                    if boundary['kind']=='matrix' and boundary['scale_per_input_position']:
                        totals['wider_same_position_matrices'] += int(boundary['output_shape'][1]>boundary['input_shape'][1])
                        totals['dynamic_offset_same_position_matrices'] += int(any(
                            any(item[3] for item in path[2]) for path in boundary['paths']))
                rows.append(row)
        assert next(records,None) is None
    captured=anchors(rows)
    result=dict(cases=len(rows),protocol_sha256=sha256(frozen).hexdigest(),summary=counts,sana_anchor=captured)
    (args.directory/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'Verified {len(rows)} normalization starts and four decoder anchors',flush=True)


if __name__ == '__main__':
    main()
