"""Strict complete-array/counter comparison of otherwise matched backend replays.

Archive integrity, source closure, native captures and geometric validity are
checked by the workload auditors. This additional check isolates backend
replacement: changing an observer, precision policy or batch size is rejected.
"""

import hashlib
import re

import numpy as np


BACKENDS = ('product_backend', 'source_encoder_backend', 'source_receiver_backend')
DEFAULTS = {'product_backend': 'torch', 'source_encoder_backend': 'torch', 'source_receiver_backend': 'torch',
            'five_setup_budget_vectors': 0, 'affine_setup_budget_vectors': 0, 'affine_vector_update_cost': 0., 'affine_epilogue': 'fp32', 'source_history': 'raw', 'cache_bits': 8, 'packed_cache_receiver': False, 'cache_plain_int8': False}
IDENTITY = ('kind', 'model', 'torch', 'gpu', 'checkpoint', 'input_sha256', 'capture_sha256',
            'baseline_sha256', 'eligible_layers')


def settings(report):
    return {**DEFAULTS, **{key: value for key, value in report['settings'].items() if key != 'cases'}}


def compare(current, reference, current_arrays, reference_arrays):
    if current.get('status') != 'complete' or reference.get('status') != 'complete':
        raise ValueError('complete backend replays required')
    if any(current.get(key) != reference.get(key) for key in IDENTITY):
        raise ValueError('unmatched model, input or execution identity')
    actual, expected = settings(current), settings(reference)
    changed = {key: (expected[key], actual[key]) for key in BACKENDS if actual[key] != expected[key]}
    if not changed or any(set(pair) - {'torch', 'engine'} for pair in changed.values()):
        raise ValueError('explicit supported backend replacement required')
    if {key: value for key, value in actual.items() if key not in BACKENDS} != {
            key: value for key, value in expected.items() if key not in BACKENDS}:
        raise ValueError('non-backend settings changed')
    for report, configuration in ((current, actual), (reference, expected)):
        if 'engine' in (configuration[key] for key in BACKENDS):
            if not re.fullmatch('[0-9a-f]{64}', report.get('product_library_sha256', '')):
                raise ValueError('native backend library fingerprint required')
            if report.get('engine', {}).get('dirty', True):
                raise ValueError('clean native engine source required')
    controls = {case['case']: case for case in reference['cases']}
    if len(controls) != len(reference['cases']):
        raise ValueError('duplicate reference case')
    seen, rows = set(), []
    for case in current['cases']:
        name = case['case']
        if name in seen or name not in controls:
            raise ValueError('duplicate or unmatched replay case')
        seen.add(name)
        control = controls[name]
        if case['status'] != 'complete' or control['status'] != 'complete':
            raise ValueError('complete backend cases required')
        if case.get('weight_preparation') != control.get('weight_preparation'):
            raise ValueError('prepared weight representation changed')
        if len(case['calls']) != len(control['calls']):
            raise ValueError('backend call coverage changed')
        implementation = {}
        for left, right in zip(case['calls'], control['calls']):
            declarations = {'producer_encoder_backend': 'source_encoder_backend',
                            'producer_receiver_backend': 'source_receiver_backend'}
            ignored = set(declarations)
            if 'source_receiver_backend' in changed:
                field = 'receiver_cell_index_bytes_materialized'
                ignored.add(field)
                capacity = implementation.setdefault(field, {'reference': 0, 'current': 0})
                for variant, call in (('current', left), ('reference', right)):
                    value = call.get(field, 0)
                    if not isinstance(value, int) or value < 0:
                        raise ValueError('invalid implementation capacity counter')
                    capacity[variant] += value
            if {k: v for k, v in left.items() if k not in ignored} != {
                    k: v for k, v in right.items() if k not in ignored}:
                raise ValueError('backend arithmetic, precision or source counters changed')
            for call, configuration in ((left, actual), (right, expected)):
                if any(field in call and call[field] != configuration[setting]
                       for field, setting in declarations.items()):
                    raise ValueError('producer backend declaration disagrees with settings')
        for key in ('raw', 'images'):
            first, second = current_arrays[name][key], reference_arrays[name][key]
            if (first.dtype != second.dtype or first.shape != second.shape
                    or first.tobytes() != second.tobytes()):
                raise ValueError('complete backend output bytes changed')
            rows.append({'case': name, 'array': key, 'shape': list(first.shape),
                         'dtype': str(first.dtype), 'sha256': hashlib.sha256(first.tobytes()).hexdigest(),
                         'call_ledgers': len(case['calls']), 'bit_identical': True,
                         'changed_backends': changed, 'implementation_capacity_bytes': implementation})
    if not seen:
        raise ValueError('nonempty backend comparison required')
    return rows


def load_arrays(report, attachments):
    result = {}
    for case in report['cases']:
        path = attachments[case['arrays'].removeprefix('results/')]
        if hashlib.sha256(path.read_bytes()).hexdigest() != case['arrays_sha256']:
            raise ValueError('backend output container changed')
        with np.load(path, allow_pickle=False) as arrays:
            result[case['case']] = {key: arrays[key].copy() for key in ('raw', 'images')}
    return result
