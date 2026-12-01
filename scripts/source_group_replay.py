"""Strict complete-output comparison when only source-cell grouping changes."""

import hashlib

from backend_replay import IDENTITY, settings


REPRESENTATION = frozenset((
    'producer_cell_channels', 'producer_observed_cells', 'activation_groups_observed',
    'source_cell_groups_observed', 'producer_header_bytes', 'producer_payload_bytes',
    'source_payload_bytes', 'receiver_source_cells_requested', 'receiver_cell_index_bytes_materialized',
))


def compare(current, reference, current_arrays, reference_arrays):
    if current.get('status') != 'complete' or reference.get('status') != 'complete':
        raise ValueError('complete source-group replays required')
    identity = (*IDENTITY, 'engine', 'product_library_sha256')
    if any(current.get(key) != reference.get(key) for key in identity):
        raise ValueError('source grouping comparison changed workload or native implementation')
    actual, expected = settings(current), settings(reference)
    group = 'producer_maximum_group'
    if ({actual.get(group), expected.get(group)} != {128, 256}
            or actual.get('source_codec') != 'continuation9'
            or actual.get('source_placement') != 'producer'
            or actual.get('source_header_format') != 'class12'
            or {k: v for k, v in actual.items() if k != group} != {k: v for k, v in expected.items() if k != group}):
        raise ValueError('only continuation source grouping 128/256 may change')
    controls = {case['case']: case for case in reference['cases']}
    if len(controls) != len(reference['cases']):
        raise ValueError('duplicate source-group control')
    seen, rows = set(), []
    for case in current['cases']:
        name = case['case']
        if name in seen or name not in controls:
            raise ValueError('duplicate or unmatched source-group case')
        seen.add(name)
        other = controls[name]
        if (case['status'] != 'complete' or other['status'] != 'complete'
                or case.get('weight_preparation') != other.get('weight_preparation')
                or len(case['calls']) != len(other['calls'])):
            raise ValueError('source grouping changed case coverage or weights')
        changes = []
        for index, (left, right) in enumerate(zip(case['calls'], other['calls'])):
            if {k: v for k, v in left.items() if k not in REPRESENTATION} != {
                    k: v for k, v in right.items() if k not in REPRESENTATION}:
                raise ValueError('source grouping changed arithmetic or precision counters')
            delta = {}
            for key in sorted(REPRESENTATION):
                a, b = left.get(key), right.get(key)
                if any(value is not None and (not isinstance(value, int) or value < 0) for value in (a, b)):
                    raise ValueError('invalid source representation counter')
                if a != b:
                    delta[key] = {'reference': b, 'current': a}
            changes.append({'call': index, 'changes': delta})
        for key in ('raw', 'images'):
            a, b = current_arrays[name][key], reference_arrays[name][key]
            if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
                raise ValueError('complete source-group output bytes changed')
            rows.append({'case': name, 'array': key, 'shape': list(a.shape), 'dtype': str(a.dtype),
                         'sha256': hashlib.sha256(a.tobytes()).hexdigest(), 'bit_identical': True,
                         'source_group': {'reference': expected[group], 'current': actual[group]},
                         'call_representation_changes': changes})
    if not seen:
        raise ValueError('nonempty source-group comparison required')
    return rows
