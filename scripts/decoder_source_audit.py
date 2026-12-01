"""Independent reconstruction of logical source ownership and copy-only paths."""

from collections import defaultdict
from math import prod


CONVOLUTIONS = {'aten.conv2d.default', 'aten.conv3d.default', 'aten.convolution.default'}


def copy_only(event):
    if event['mutable'] or len(event['outputs']) != 1:
        return False
    inputs, outputs = event['inputs'], event['outputs']
    if not inputs or any(row['dtype'] != outputs[0]['dtype'] for row in inputs):
        return False
    operation, options = event['operation'], event.get('operator_options', {})
    if operation == 'aten.clone.default':
        return len(inputs) == 1 and inputs[0]['shape'] == outputs[0]['shape']
    if operation == 'aten.cat.default':
        dimension = options.get('dim', 0)
        if dimension not in (0, 2) or any(len(row['shape']) != 5 for row in inputs):
            return False
        signatures = [tuple(value for axis, value in enumerate(row['shape']) if axis != dimension) for row in inputs]
        return all(value == signatures[0] for value in signatures)
    if operation in ('aten.pad.default', 'aten.constant_pad_nd.default'):
        return (len(inputs) == 1 and options.get('mode', 'constant') == 'constant'
                and options.get('value') in (None, 0) and 'pad' in options
                and len(options['pad']) <= 2 * (len(inputs[0]['shape']) - 2)
                and all(isinstance(value, int) and value >= 0 for value in options['pad']))
    return False


def audit(record):
    events, storages, calls = record['events'], record['storages'], record['calls']
    for items in (events, storages, calls):
        if [row['id'] for row in items] != list(range(len(items))):
            raise ValueError('noncontiguous graph identifiers')
    consumers = defaultdict(list)
    for event in events:
        input_ids = {row['storage'] for row in event['inputs']}
        inferred_view = bool(event['outputs']) and not event['mutable'] and all(row['storage'] in input_ids for row in event['outputs'])
        if inferred_view != event['alias_only']:
            raise ValueError('alias-only declaration differs from graph edges')
        for tensor in event['inputs'] + event['outputs']:
            identifier = tensor['storage']
            if not 0 <= identifier < len(storages) or prod(tensor['shape']) != tensor['elements']:
                raise ValueError('invalid tensor/storage geometry')
            birth = storages[identifier]['created_event']
            if birth is not None and birth > event['id']:
                raise ValueError('storage used before its producer')
        call = event['convolution_call']
        if call is not None and not (calls[call]['start_event'] <= event['id'] < calls[call]['end_event']):
            raise ValueError('event outside its declared convolution call')
        if not inferred_view:
            for identifier in input_ids:
                consumers[identifier].append(event)
    candidates = {call['id'] for call in calls if call['candidate']}
    graph_outputs = {tensor['storage'] for tensor in record['output']}
    original = {row['storage']: row for row in record['summary']['sources']}
    source_calls = defaultdict(list)
    for call in calls:
        if call['candidate']:
            source_calls[call['input']['storage']].append(call['id'])
    if original.keys() != source_calls.keys():
        raise ValueError('source storage coverage changed')
    rows = []
    for source, identifiers in source_calls.items():
        uses = consumers[source]
        raw = [event for event in uses if event['convolution_call'] not in candidates]
        mutable = [event['id'] for event in uses if event['mutable']]
        birth = storages[source]['created_event']
        exclusive = bool(uses) and not raw and not mutable and source not in graph_outputs and birth is not None
        expected = {'storage': source, 'storage_bytes': storages[source]['bytes'],
                    'producer_event': birth, 'producer_operation': events[birth]['operation'] if birth is not None else 'external',
                    'candidate_calls': identifiers, 'logical_nonview_uses': [event['id'] for event in uses],
                    'external_raw_uses': [{'event': event['id'], 'operation': event['operation']} for event in raw],
                    'mutable_uses': mutable, 'graph_output_alias': source in graph_outputs,
                    'convolution_exclusive_producer_storage': exclusive}
        if expected != original[source]:
            raise ValueError('independent source ownership summary differs')
        visited, pending, terminals, barriers, leaves = set(), [source], set(), set(), set()
        while pending:
            current = pending.pop()
            if current in visited:
                continue
            visited.add(current)
            if current in graph_outputs:
                barriers.add(('graph-output', current))
            if not consumers[current]:
                leaves.add(current)
            for event in consumers[current]:
                if event['mutable']:
                    barriers.add((event['operation'], event['id']))
                elif event['operation'] in CONVOLUTIONS and event['convolution_call'] in candidates:
                    terminals.add(event['id'])
                elif copy_only(event):
                    pending.extend(row['storage'] for row in event['outputs'])
                else:
                    barriers.add((event['operation'], event['id']))
        candidate = birth is not None and bool(terminals) and not barriers
        rows.append({**expected, 'copy_path_no_arithmetic_barriers': candidate,
                     'copy_path_closed_without_unobserved_leaves': candidate and not leaves,
                     'copy_path_storages': sorted(visited), 'terminal_convolution_events': sorted(terminals),
                     'copy_path_barriers': sorted(barriers), 'unobserved_copy_leaves': sorted(leaves)})
    summary = {'convolution_calls': len(calls), 'candidate_calls': len(candidates),
               'unique_candidate_source_storages': len(rows),
               'candidate_source_storage_bytes': sum(row['storage_bytes'] for row in rows),
               'convolution_exclusive_storage_bytes': sum(row['storage_bytes'] for row in rows if row['convolution_exclusive_producer_storage']),
               'convolution_exclusive_storages': sum(row['convolution_exclusive_producer_storage'] for row in rows)}
    if summary != {key: value for key, value in record['summary'].items() if key != 'sources'}:
        raise ValueError('independent source ownership totals differ')
    summary.update({name: sum(row[field] for row in rows) for name, field in (
        ('copy_path_candidates', 'copy_path_no_arithmetic_barriers'),
        ('fully_observed_copy_path_candidates', 'copy_path_closed_without_unobserved_leaves'))})
    return summary, rows
