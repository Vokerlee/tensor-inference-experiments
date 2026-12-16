"""Trace coordinate-local convolution paths to channel/spatial coupling cuts."""

import argparse
import gzip
from hashlib import sha256
import json
from math import prod
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'data/decoder-channel-readiness-20261216/protocol.json'
POINTWISE = frozenset('clone contiguous to _to_copy type_as add sub mul div pow neg relu silu gelu tanh sigmoid '
                      'clamp clamp_min clamp_max rsqrt sqrt exp dropout'.split())
MATRIX = frozenset('convolution _convolution conv2d conv3d linear mm bmm matmul addmm scaled_dot_product_attention'.split())
REDUCTION = frozenset('mean sum amax var linalg_vector_norm'.split())


def sig(tensor):
    return (tensor['storage'], tensor['offset'], tuple(tensor['shape']), tuple(tensor['stride']), tensor['dtype'])


def read_traces(protocol):
    for path, digest in protocol['traces'].items():
        raw = (ROOT / path).read_bytes()
        assert sha256(raw).hexdigest() == digest
        yield json.loads(gzip.decompress(raw))


def data_inputs(event):
    operation = event['operation'].split('.')[1]
    if operation in ('expand_as', 'type_as', 'view_as', 'reshape_as'):
        return event['inputs'][:1]
    return event['inputs']


def pointwise(event):
    operation = event['operation'].split('.')[1]
    if operation == 'dropout':
        options = event['operator_options']
        return options.get('train') is False or options.get('p') == 0
    return operation in POINTWISE


def alias_axis(event, x, y, axis):
    if x['storage'] != y['storage'] or x['dtype'] != y['dtype']:
        return None
    if sig(x) == sig(y):
        return axis
    a, b = x['shape'], y['shape']
    if event['operation'] == 'aten.slice.Tensor':
        dim = event['operator_options'].get('dim')
        if dim is not None:
            dim %= len(a)
        if (len(a) == len(b) and dim is not None and dim != axis
                and all(left == right for i, (left, right) in enumerate(zip(a, b)) if i != dim)
                and b[dim] <= a[dim] and x['stride'] == y['stride']):
            stride = x['stride'][dim]
            distance = y['offset'] - x['offset']
            if stride > 0 and distance >= 0 and distance % stride == 0 and distance // stride + b[dim] <= a[dim]:
                return axis
    x_axes = sorted((n, d) for n, d in zip(a, x['stride'], strict=True) if n != 1)
    y_axes = sorted((n, d) for n, d in zip(b, y['stride'], strict=True) if n != 1)
    if x_axes != y_axes or x['offset'] != y['offset'] or a[axis] <= 1:
        return None
    candidates = [i for i, key in enumerate(zip(b, y['stride'], strict=True)) if key == (a[axis], x['stride'][axis])]
    return candidates[0] if len(candidates) == 1 else None


def reduction(event, inputs):
    op = event['operation'].split('.')[1]
    tensor, axis = inputs[0]
    shape = tensor['shape']
    options = event['operator_options']
    if op in ('group_norm', 'native_group_norm') and axis == 1 and len(shape) >= 3:
        groups = options.get('num_groups', options.get('group'))
        if type(groups) is int and groups > 0 and shape[1] % groups == 0:
            return 'group_norm', tuple(range(1, len(shape))), shape[1] // groups, prod(shape[2:])
    if op in REDUCTION and 'dim' in options:
        dims = options['dim']
        if type(dims) is int:
            dims = [dims]
        if not isinstance(dims, list) or not dims or any(type(d) is not int or not -len(shape) <= d < len(shape) for d in dims):
            return None
        axes = tuple(sorted({d % len(shape) for d in dims}))
        return op, axes, shape[axis] if axis in axes else 1, prod(shape[d] for d in axes if d != axis)
    return None


class Cut:
    def __init__(self, trace, call):
        self.trace = trace
        self.active = {sig(x): 1 for x in call['output']}
        self.taint = {}
        self.out = {}
        self.start = call['start_event']

    def record(self, event, kind, **metadata):
        self.out[event['id'], kind] = dict(event=event['id'], operation=event['operation'], kind=kind, **metadata)

    def step(self, event):
        primary = data_inputs(event)
        active = [(tensor, self.active[sig(tensor)]) for tensor in primary if sig(tensor) in self.active]
        tainted = set().union(*(self.taint.get(sig(x), ()) for x in primary))
        if event['mutable']:
            affected = {x['storage'] for x in event['inputs']}
            live = active or tainted or any(key[0] in affected for key in (*self.active, *self.taint))
            if live:
                self.record(event, 'mutation')
                self.active = {key: axis for key, axis in self.active.items() if key[0] not in affected}
                self.taint = {key: value for key, value in self.taint.items() if key[0] not in affected}
            return
        if not active and not tainted:
            return
        if event['alias_only']:
            for output in event['outputs']:
                key = sig(output)
                if tainted:
                    self.taint[key] = tainted
                if active:
                    axes = {alias_axis(event, tensor, output, axis) for tensor, axis in active}
                    if len(axes) == 1 and None not in axes:
                        self.active[key] = axes.pop()
                    else:
                        self.record(event, 'opaque-alias')
            return
        if active:
            cut = reduction(event, active)
            if cut is not None:
                op, axes, channels, positions = cut
                tensor, axis = active[0]
                self.record(event, 'reduction', operator=op, axes=list(axes), channel_axis=axis,
                            channel_extent=channels, spatial_extent=positions, shape=tensor['shape'],
                            options=event['operator_options'])
                for output in event['outputs']:
                    self.taint[sig(output)] = {event['id']}
                return
            if pointwise(event) and tainted:
                self.record(event, 'rejoin', reductions=sorted(tainted))
                return
            if pointwise(event) and len(event['outputs']) == 1:
                output = event['outputs'][0]
                axes = {axis for tensor, axis in active if tensor['shape'] == output['shape']}
                if len(axes) == 1 and all(tensor['shape'] == output['shape'] for tensor, _ in active):
                    self.active[sig(output)] = axes.pop()
                    late = set()
                    for x in primary:
                        if sig(x) not in self.active:
                            source = self.trace['storages'][x['storage']]['created_event']
                            if source is not None and source >= self.start:
                                late.add(x['storage'])
                    if late:
                        self.record(event, 'late-side', storages=sorted(late))
                    return
            operation = event['operation'].split('.')[1]
            self.record(event, 'matrix' if operation in MATRIX else 'opaque')
        elif pointwise(event):
            for output in event['outputs']:
                self.taint[sig(output)] = tainted

    def finished(self):
        output = [x['storage'] for x in self.trace['output'] if sig(x) in self.active]
        return dict(boundaries=[self.out[key] for key in sorted(self.out)], graph_outputs=sorted(set(output)))


def describe(trace, call, cut):
    producer = trace['events'][call['end_event'] - 1]
    assert producer['operation'] in ('aten.conv2d.default', 'aten.conv3d.default')
    weight = producer['inputs'][1]['shape']
    shape = call['output'][0]['shape']
    assert shape[1] == weight[0] and shape[0] > 0
    return dict(model=trace['model'], call=call['id'], name=call['name'], shape=shape,
                macs=prod(weight) * shape[0] * prod(shape[2:]), **cut.finished())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    frozen = PROTOCOL.read_bytes()
    protocol = json.loads(frozen)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'cases.jsonl').open('w', encoding='utf-8') as output:
        for trace in read_traces(protocol):
            for call in trace['calls']:
                if call['candidate']:
                    cut = Cut(trace, call)
                    for event in trace['events'][call['end_event']:]:
                        cut.step(event)
                    print(json.dumps(describe(trace, call, cut), separators=(',', ':')), file=output)
    (args.output / 'protocol.txt').write_text(sha256(frozen).hexdigest() + '\n')


if __name__ == '__main__':
    main()
