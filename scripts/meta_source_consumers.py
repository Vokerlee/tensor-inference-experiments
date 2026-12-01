"""Conservative storage-alias consumer tracing for shape-only decoder graphs.

This records logical ATen uses, not allocated hardware memory or compiler
fusion. Storage handles are retained to prevent identifier recycling; only
meta tensors are accepted, so this cannot accidentally retain model data.
"""

from collections import defaultdict

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten


class SourceConsumers(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.storages = []
        self.events = []
        self.calls = []
        self._storage_ids = {}
        self._handles = []
        self._stack = []

    def tensor(self, tensor):
        if tensor.device.type != 'meta' or tensor.layout != torch.strided:
            raise ValueError('strided meta tensors required; real values must not be retained')
        storage = tensor.untyped_storage()
        address = storage._cdata
        if address not in self._storage_ids:
            identifier = len(self.storages)
            self._storage_ids[address] = identifier
            self._handles.append(storage)
            self.storages.append({'id': identifier, 'bytes': storage.nbytes(), 'created_event': None})
        return {'storage': self._storage_ids[address], 'shape': list(tensor.shape),
                'stride': list(tensor.stride()), 'offset': tensor.storage_offset(),
                'dtype': str(tensor.dtype), 'elements': tensor.numel(),
                'logical_bytes': tensor.numel() * tensor.element_size()}

    def tensors(self, tree):
        return [self.tensor(value) for value in tree_flatten(tree)[0] if isinstance(value, torch.Tensor)]

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        inputs = self.tensors((args, kwargs))
        before = len(self.storages)
        result = func(*args, **kwargs)
        outputs = self.tensors(result)
        index = len(self.events)
        for storage in self.storages[before:]:
            storage['created_event'] = index
        input_ids = {row['storage'] for row in inputs}
        mutable = func._schema.is_mutable
        alias_only = bool(outputs) and not mutable and all(row['storage'] in input_ids for row in outputs)
        options = {}
        arguments = {item.name: value for item, value in zip(func._schema.arguments, args)}
        arguments.update(kwargs)
        for name, value in arguments.items():
            leaves = tree_flatten(value)[0]
            if not any(isinstance(item, torch.Tensor) for item in leaves):
                options[name] = value if all(isinstance(item, (str, int, float, bool, type(None))) for item in leaves) else str(value)
        self.events.append({'id': index, 'operation': str(func), 'inputs': inputs, 'outputs': outputs,
                            'mutable': mutable, 'alias_only': alias_only,
                            'operator_options': options,
                            'convolution_call': self._stack[-1] if self._stack else None})
        return result

    def start(self, name, layer, inputs, kwargs):
        value = inputs[0] if inputs else kwargs.get('x', kwargs.get('input'))
        candidate = (layer.groups == 1 and tuple(layer.kernel_size)[-2:] == (3, 3)
                     and all(v == 1 for v in layer.stride) and all(v == 1 for v in layer.dilation))
        identifier = len(self.calls)
        self.calls.append({'id': identifier, 'name': name, 'kind': type(layer).__name__,
                           'candidate': candidate, 'kernel': list(layer.kernel_size),
                           'input': self.tensor(value), 'start_event': len(self.events)})
        self._stack.append(identifier)

    def finish(self, output):
        identifier = self._stack.pop()
        self.calls[identifier].update(end_event=len(self.events), output=self.tensors(output))

    def summary(self, graph_output):
        if self._stack:
            raise ValueError('unfinished convolution trace')
        graph_outputs = {row['storage'] for row in self.tensors(graph_output)}
        consumers = defaultdict(list)
        for event in self.events:
            if not event['alias_only']:
                for identifier in {row['storage'] for row in event['inputs']}:
                    consumers[identifier].append(event)
        candidates = {row['id'] for row in self.calls if row['candidate']}
        unique = {}
        for call in self.calls:
            if not call['candidate']:
                continue
            source = call['input']['storage']
            if source not in unique:
                uses = consumers[source]
                raw = [event for event in uses if event['convolution_call'] not in candidates]
                writes = [event['id'] for event in uses if event['mutable']]
                created = self.storages[source]['created_event']
                replaceable = bool(uses) and not raw and not writes and source not in graph_outputs and created is not None
                unique[source] = {'storage': source, 'storage_bytes': self.storages[source]['bytes'],
                                  'producer_event': created, 'producer_operation': self.events[created]['operation'] if created is not None else 'external',
                                  'candidate_calls': [], 'logical_nonview_uses': [event['id'] for event in uses],
                                  'external_raw_uses': [{'event': event['id'], 'operation': event['operation']} for event in raw],
                                  'mutable_uses': writes, 'graph_output_alias': source in graph_outputs,
                                  'convolution_exclusive_producer_storage': replaceable}
            unique[source]['candidate_calls'].append(call['id'])
        sources = list(unique.values())
        return {'convolution_calls': len(self.calls), 'candidate_calls': len(candidates),
                'unique_candidate_source_storages': len(sources),
                'candidate_source_storage_bytes': sum(row['storage_bytes'] for row in sources),
                'convolution_exclusive_storage_bytes': sum(row['storage_bytes'] for row in sources if row['convolution_exclusive_producer_storage']),
                'convolution_exclusive_storages': sum(row['convolution_exclusive_producer_storage'] for row in sources),
                'sources': sources}


def trace(model, execute):
    recorder = SourceConsumers()
    handles = []
    for name, layer in model.named_modules():
        if isinstance(layer, (torch.nn.Conv2d, torch.nn.Conv3d)):
            handles.append(layer.register_forward_pre_hook(
                lambda module, inputs, kwargs, name=name: recorder.start(name, module, inputs, kwargs), with_kwargs=True))
            handles.append(layer.register_forward_hook(lambda module, inputs, output: recorder.finish(output)))
    try:
        with recorder:
            output = execute()
        summary = recorder.summary(output)
    finally:
        for handle in handles:
            handle.remove()
    return {'events': recorder.events, 'storages': recorder.storages,
            'calls': recorder.calls, 'output': recorder.tensors(output), 'summary': summary}
