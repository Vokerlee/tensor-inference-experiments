"""Independent exact-output and owned-state checks for encoded causal history."""

import hashlib
import re
from math import gcd, prod

from backend_replay import IDENTITY, settings


SCOPE = 'unique current unpadded frames; independently owned encoded causal state'
SOURCE_FIELDS = frozenset((
    'producer_source_values', 'producer_observed_cells', 'producer_code_bytes',
    'producer_continuation_bytes', 'producer_header_bytes', 'producer_payload_bytes',
    'producer_bf16_bytes_equivalent', 'producer_scope', 'activation_groups_observed',
    'source_values_max_observed', 'source_cell_groups_observed', 'source_payload_bytes',
    'source_bf16_bytes_equivalent', 'source_byte_scope',
))
STATE_FIELDS = frozenset((
    'encoded_history_frames_read', 'encoded_history_payload_bytes_read',
    'encoded_current_payload_bytes', 'encoded_cache_copy_write_bytes',
    'raw_bf16_history_retained_values', 'unmodified_raw_cache_bytes_observed',
    'encoded_history_bytes_retained', 'encoded_history_slots_observed',
))


def audit_source9_state(case, encoded_layers):
    """Check owned source9 state from geometry without comparing arithmetic."""
    retained, lengths, rows = {}, {}, []
    for index, actual in enumerate(case['calls']):
        layer = actual['layer']
        if layer not in encoded_layers:
            if 'encoded_history_frames_read' in actual:
                raise ValueError('unexpected encoded history layer')
            continue
        batch, channels, time, height, width = actual['input_shape']
        group = gcd(128, channels)
        cells = batch * height * width * channels // group
        if batch != 1 or channels % 16 or cells % 2 or actual['producer_cell_channels'] != group:
            raise ValueError('unsupported independent-frame geometry')
        values = prod(actual['input_shape'])
        frame_bytes = channels * height * width * 9 // 8 + 3 * (cells // 2)
        size = time * frame_bytes
        history = actual['cache_shape']
        history_frames = 0 if history is None else history[2]
        if history_frames != lengths.get(layer, 0):
            raise ValueError('encoded history lifetime differs from native cache indices')
        lengths[layer] = min(2, history_frames + time)
        retained[layer] = lengths[layer] * frame_bytes
        fields = {
            'producer_source_values': values, 'producer_observed_cells': values // group,
            'producer_code_bytes': values, 'producer_continuation_bytes': values // 8,
            'producer_header_bytes': time * 3 * (cells // 2), 'producer_payload_bytes': size,
            'producer_bf16_bytes_equivalent': values * 2, 'producer_scope': SCOPE,
            'activation_groups_observed': values // group, 'source_values_max_observed': values,
            'source_cell_groups_observed': values // group, 'source_payload_bytes': size,
            'source_bf16_bytes_equivalent': values * 2, 'source_byte_scope': SCOPE,
            'encoded_history_frames_read': history_frames,
            'encoded_history_payload_bytes_read': history_frames * frame_bytes,
            'encoded_current_payload_bytes': size, 'encoded_cache_copy_write_bytes': 0,
            'raw_bf16_history_retained_values': 0, 'encoded_history_bytes_retained': sum(retained.values()),
            'encoded_history_slots_observed': len(retained),
        }
        if any(actual.get(key) != value for key, value in fields.items()):
            raise ValueError('independent source/owned-history capacity ledger differs')
        raw = actual['unmodified_raw_cache_bytes_observed']
        if not isinstance(raw, int) or isinstance(raw, bool) or raw < 0:
            raise ValueError('invalid observed unmodified raw-cache capacity')
        rows.append({'call': index, 'layer': layer, 'current_source_values': values,
                     'current_payload_bytes': size, 'history_frames': history_frames,
                     'history_payload_extent_bytes': history_frames * frame_bytes,
                     'owned_history_bytes_after_call': sum(retained.values()),
                     'unmodified_raw_cache_bytes_observed': raw,
                     'raw_bf16_history_retained_values': 0})
    state = case['encoded_history_state']
    maximum = max((row['owned_history_bytes_after_call'] + row['unmodified_raw_cache_bytes_observed'] for row in rows), default=0)
    if (set(retained) != set(encoded_layers) or state['layers'] != sorted(encoded_layers)
            or state['retained_payload_bytes_before_context_release'] != sum(retained.values())
            or state['native_feature_cache_cleared_after_decode'] is not True
            or state['max_observed_cache_bytes_after_encoded_call'] != maximum):
        raise ValueError('owned-history summary or lifecycle declaration differs')
    return rows


def audit_calls(case, reference, encoded_layers):
    if len(case['calls']) != len(reference['calls']):
        raise ValueError('encoded history call coverage changed')
    for actual, expected in zip(case['calls'], reference['calls']):
        if expected['layer'] not in encoded_layers:
            if actual != expected:
                raise ValueError('unmodified raw-history layer changed')
            continue
        ignored = SOURCE_FIELDS | STATE_FIELDS
        if {k: v for k, v in actual.items() if k not in ignored} != {k: v for k, v in expected.items() if k not in ignored}:
            raise ValueError('history replacement changed arithmetic, precision or receiving work')
    return audit_source9_state(case, encoded_layers)


def compare(current, reference, current_arrays, reference_arrays, encoded_layers):
    if (current.get('status') != 'complete' or reference.get('status') != 'complete'
            or current.get('kind') != 'wan-encoded-history-decoder'):
        raise ValueError('complete encoded-history and raw-history reports required')
    identity = tuple(key for key in IDENTITY if key != 'kind') + ('engine', 'product_library_sha256')
    if any(current.get(key) != reference.get(key) for key in identity):
        raise ValueError('encoded-history workload or native implementation changed')
    actual, expected = settings(current), settings(reference)
    reference_kind = {'two-tap': 'wan-five-product-decoder', 'hybrid': 'wan-hybrid-product-decoder'}.get(actual.get('temporal_algorithm'))
    if (reference.get('kind') != reference_kind or not encoded_layers
            or any(actual[key] != 'engine' for key in ('product_backend', 'source_encoder_backend', 'source_receiver_backend'))
            or current.get('engine', {}).get('dirty', True)
            or not re.fullmatch('[0-9a-f]{64}', current.get('product_library_sha256', ''))):
        raise ValueError('matched native five/hybrid implementation and encoded layers required')
    if (actual['source_history'] != 'encoded-frames' or expected['source_history'] != 'raw'
            or {k: v for k, v in actual.items() if k != 'source_history'} != {k: v for k, v in expected.items() if k != 'source_history'}):
        raise ValueError('only source history ownership may change')
    controls = {case['case']: case for case in reference['cases']}
    seen, results = set(), []
    for case in current['cases']:
        name = case['case']
        if name in seen or name not in controls:
            raise ValueError('duplicate or unmatched encoded-history case')
        seen.add(name)
        control = controls[name]
        if case['status'] != 'complete' or control['status'] != 'complete':
            raise ValueError('complete encoded-history cases required')
        ledger = audit_calls(case, control, encoded_layers)
        for key in ('raw', 'images'):
            a, b = current_arrays[name][key], reference_arrays[name][key]
            if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
                raise ValueError('complete encoded-history output bytes changed')
            results.append({'case': name, 'array': key, 'shape': list(a.shape), 'dtype': str(a.dtype),
                            'sha256': hashlib.sha256(a.tobytes()).hexdigest(), 'bit_identical': True,
                            'encoded_call_ledgers': ledger})
    if not results:
        raise ValueError('nonempty encoded-history comparison required')
    return results
