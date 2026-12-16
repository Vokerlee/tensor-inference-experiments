"""Locate the first late-scale-dependent operations in captured decoder paths."""

import argparse
import gzip
from hashlib import sha256
import io
import json
from math import prod
from pathlib import Path
import zipfile

from decoder_channel_readiness import alias_axis, data_inputs, sig

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'data/decoder-late-scale-20261216/protocol.json'
COPY = frozenset('clone contiguous to _to_copy type_as dropout'.split())
AFFINE = frozenset('add sub mul div neg'.split())
NONLINEAR = frozenset('relu leaky_relu silu gelu sigmoid tanh clamp clamp_min clamp_max softmax _softmax'.split())
MATRIX = frozenset('conv2d conv3d convolution _convolution linear mm addmm matmul bmm'.split())


def load(settings):
    parent = (ROOT / settings['parent']).read_bytes()
    assert sha256(parent).hexdigest() == settings['parent_sha256']
    with zipfile.ZipFile(io.BytesIO(parent)) as z:
        cases = [json.loads(row) for row in z.read('cases.jsonl').splitlines()]
    for path, digest in settings['traces'].items():
        blob = (ROOT / path).read_bytes()
        assert sha256(blob).hexdigest() == digest
        trace = json.loads(gzip.decompress(blob))
        selected = [case for case in cases if case['model'] == trace['model']]
        seeds = {}
        for case in selected:
            reductions = {row['event']: row for row in case['boundaries'] if row['kind'] == 'reduction'}
            for row in reductions.values():
                if row['operator'] == 'group_norm':
                    seeds[row['event']] = ('fused_group_norm', (row['event'],), row['channel_axis'], row['spatial_extent'])
            for row in case['boundaries']:
                if row['kind'] != 'rejoin' or len(row['reductions']) != 1:
                    continue
                info = reductions[row['reductions'][0]]
                seeds[row['event']] = ('explicit_scalar', tuple(row['reductions']),
                                       info['channel_axis'], info['spatial_extent'])
        for event_id, direct in rms_starts(trace):
            assert event_id not in seeds or seeds[event_id] == direct
            seeds[event_id] = direct
        yield trace, seeds


def op(event):
    return event['operation'].split('.')[1]


def rms_starts(trace):
    """Find explicit positive-epsilon RMS chains independently of convolution reachability."""
    def producer(tensor, operation):
        created = trace['storages'][tensor['storage']]['created_event']
        if created is None:
            return None
        event = trace['events'][created]
        if op(event) == operation and len(event['outputs']) == 1 and sig(event['outputs'][0]) == sig(tensor):
            return event
        return None

    for event in trace['events']:
        if op(event) != 'mul' or len(event['inputs']) != 2 or len(event['outputs']) != 1:
            continue
        for x, scale in (event['inputs'], list(reversed(event['inputs']))):
            rsqrt = producer(scale, 'rsqrt')
            if rsqrt is None:
                continue
            shift = producer(rsqrt['inputs'][0], 'add')
            if shift is None or shift['operator_options'].get('other', 0) <= 0 or len(shift['inputs']) != 1:
                continue
            mean = producer(shift['inputs'][0], 'mean')
            if mean is None or mean['operator_options'].get('keepdim') is not True:
                continue
            dims = mean['operator_options'].get('dim')
            power = producer(mean['inputs'][0], 'pow')
            if not isinstance(dims, list) or len(dims) != 1 or power is None or power['operator_options'].get('exponent') != 2:
                continue
            source = power['inputs'][0]
            cast = producer(source, 'to')
            original = cast['inputs'][0] if cast is not None else source
            if sig(original) != sig(x) or event['outputs'][0]['shape'] != x['shape']:
                continue
            axis = dims[0] % len(x['shape'])
            yield event['id'], ('explicit_scalar', (mean['id'],), axis, 1)


def tainted_keys(events, roots):
    keys = set()
    for event in events:
        if event['id'] in roots or any(sig(x) in keys for x in data_inputs(event)):
            keys.update(sig(x) for x in event['outputs'])
    return keys


def initial_axis(trace, start, roots, proposed):
    seed = trace['events'][start]
    assert len(seed['outputs']) == 1
    target = seed['outputs'][0]
    if start in roots:
        return proposed
    reduction = trace['events'][roots[0]]
    assert proposed < len(reduction['inputs'][0]['shape']) and target['shape'] == reduction['inputs'][0]['shape']
    return proposed


class Walk:
    def __init__(self, trace, start, seed):
        self.trace = trace
        self.start = start
        self.family, self.roots, proposed, self.spatial_extent = seed
        self.shape = trace['events'][start]['outputs'][0]['shape']
        axis = initial_axis(trace, start, self.roots, proposed)
        self.live = {sig(trace['events'][start]['outputs'][0]): (axis, (), (), ())}
        self.taint = tainted_keys(trace['events'][self.roots[0]:], self.roots)
        self.boundaries = {}

    def stop(self, event, kind, paths, **details):
        key = (event['id'], kind)
        packed = tuple(sorted(set(paths)))
        if key in self.boundaries:
            previous = self.boundaries[key]['paths']
            packed = tuple(sorted({*previous, *packed}))
        self.boundaries[key] = dict(event=event['id'], operation=event['operation'], kind=kind,
                                    paths=packed, **details)

    def step(self, event):
        primary = data_inputs(event)
        found = [(x, self.live[sig(x)]) for x in primary if sig(x) in self.live]
        if event['mutable']:
            stores = {x['storage'] for x in event['inputs']}
            paths = [path for key, path in self.live.items() if key[0] in stores]
            if paths:
                self.stop(event, 'mutation', paths)
                self.live = {key: path for key, path in self.live.items() if key[0] not in stores}
            return
        if not found:
            return
        name = op(event)
        paths = [path for _, path in found]
        if event['alias_only']:
            for output in event['outputs']:
                transferred = []
                for x, path in found:
                    position = alias_axis(event, x, output, path[0])
                    if position is not None:
                        transferred.append((position, *path[1:]))
                if transferred and len(set(transferred)) == 1:
                    self.live[sig(output)] = transferred[0]
                else:
                    self.stop(event, 'unresolved_alias', paths)
            return
        if name in NONLINEAR:
            self.stop(event, 'nonlinear', paths, homogeneous=name in ('relu', 'leaky_relu'))
            return
        if name in MATRIX:
            first = event['inputs'][0]
            weight = event['inputs'][1]
            is_conv = name in ('conv2d', 'conv3d', 'convolution', '_convolution')
            shape = weight['shape']
            pointwise = is_conv and len(shape) >= 3 and all(size == 1 for size in shape[2:])
            direct_scale = pointwise and self.family == 'explicit_scalar' and self.spatial_extent == 1 and sig(first) in self.live
            self.stop(event, 'matrix', paths, pointwise_conv=pointwise, scale_per_input_position=direct_scale,
                      input_shape=first['shape'], output_shape=event['outputs'][0]['shape'], weight_shape=shape)
            return
        stochastic = name == 'dropout' and event['operator_options'].get('train') is not False and event['operator_options'].get('p') != 0
        if (len(found) != 1 or len(event['outputs']) != 1 or stochastic
                or (name not in COPY and name not in AFFINE)):
            self.stop(event, 'unresolved', paths)
            return
        x, path = found[0]
        output = event['outputs'][0]
        side = [part for part in primary if sig(part) not in self.live]
        if (x['shape'] != output['shape'] or (name == 'div' and sig(primary[0]) != sig(x))
                or (name in AFFINE and any(sig(part) in self.taint for part in side))):
            self.stop(event, 'unresolved_affine', paths)
            return
        axis, casts, offsets, late = path
        if x['dtype'] != output['dtype']:
            casts = (*casts, event['id'])
        add_refs = []
        live_late = []
        if name in AFFINE:
            for part in side:
                creator = self.trace['storages'][part['storage']]['created_event']
                if creator is not None and creator >= self.roots[0]:
                    live_late.append(part['storage'])
                if name in ('add', 'sub'):
                    add_refs.append((event['id'], part['storage'], prod(part['shape']), creator is not None))
            if name in ('add', 'sub') and 'other' in event['operator_options'] and event['operator_options']['other'] != 0:
                add_refs.append((event['id'], -1, 1, False))
        self.live[sig(output)] = (axis, casts, (*offsets, *add_refs), (*late, *live_late))

    def result(self):
        return dict(model=self.trace['model'], start=self.start, family=self.family,
                    roots=self.roots, shape=self.shape,
                    boundaries=[self.boundaries[k] for k in sorted(self.boundaries)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    settings = json.loads(raw)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'cases.jsonl').open('w', encoding='utf-8') as output:
        for trace, seeds in load(settings):
            for start, seed in sorted(seeds.items()):
                walk = Walk(trace, start, seed)
                for event in trace['events'][start+1:]:
                    walk.step(event)
                print(json.dumps(walk.result(), separators=(',', ':')), file=output)
    (args.output / 'protocol.txt').write_text(sha256(raw).hexdigest() + '\n')


if __name__ == '__main__':
    main()
