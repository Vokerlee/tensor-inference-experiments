"""Independent geometry/capacity audit for lossy packed causal-cache replays.

This screen requires every retained frame to use the requested packed width.
Endpoint fallback is supported by execution but deliberately rejected here:
a mixed-format evidence campaign needs its own per-frame format ledger.
"""

from copy import deepcopy
from math import gcd, prod
import re

import numpy as np

from backend_replay import BACKENDS, IDENTITY, settings
from encoded_history_replay import SOURCE_FIELDS, SCOPE
from temporal_source_ledger import audit_case, expected_counts


def audit_state(case, encoded_layers, bits, *, packed_receiver=False):
    if bits not in range(2, 9):
        raise ValueError('uniform packed cache width2..8 required')
    retained, lengths, rows = {}, {}, []
    for index, call in enumerate(case['calls']):
        layer = call['layer']
        if layer not in encoded_layers:
            if 'encoded_history_frames_read' in call:
                raise ValueError('unexpected encoded cache layer')
            continue
        batch, channels, time, height, width = call['input_shape']
        group = gcd(128, channels)
        values = channels * height * width
        cells = values // group
        if batch != 1 or channels % 16 or cells % 2:
            raise ValueError('unsupported independent packed frame geometry')
        headers = 3 * (cells // 2)
        full = values * 9 // 8 + headers
        packed = (values * bits + 7) // 8 + headers
        previous = lengths.get(layer, 0)
        cache_shape = None if previous == 0 else [1, channels, previous, height, width]
        if call['cache_shape'] != cache_shape:
            raise ValueError('cache lifetime or native shape differs')
        lengths[layer] = min(2, previous + time)
        retained[layer] = lengths[layer] * packed
        expected = {
            'producer_source_values': time * values, 'producer_observed_cells': time * cells,
            'producer_cell_channels': group, 'producer_code_bytes': time * values,
            'producer_continuation_bytes': time * values // 8, 'producer_header_bytes': time * headers,
            'producer_payload_bytes': time * full, 'producer_bf16_bytes_equivalent': time * values * 2,
            'producer_scope': SCOPE, 'activation_groups_observed': time * cells,
            'source_values_max_observed': time * values, 'source_cell_groups_observed': time * cells,
            'source_payload_bytes': time * full, 'source_bf16_bytes_equivalent': time * values * 2,
            'source_byte_scope': SCOPE, 'encoded_current_payload_bytes': time * full,
            'encoded_history_frames_read': previous, 'encoded_history_payload_bytes_read': previous * packed,
            'encoded_history_carrier_temporary_bytes': 0 if packed_receiver else previous * values * 9 // 8,
            'encoded_cache_requested_bits': bits, 'encoded_history_packed_frames': previous,
            'encoded_cache_packed_frames_retained': lengths[layer],
            'encoded_cache_source9_fallback_frames_retained': 0,
            'encoded_cache_copy_write_bytes': 0, 'raw_bf16_history_retained_values': 0,
            'encoded_history_bytes_retained': sum(retained.values()),
            'encoded_history_slots_observed': len(retained),
        }
        if packed_receiver or 'encoded_history_receiver' in call:
            expected['encoded_history_receiver'] = 'packed-native' if packed_receiver else 'expanded-source9'
        if any(call.get(key) != value for key, value in expected.items()):
            raise ValueError('packed source/state capacity or format differs')
        raw = call['unmodified_raw_cache_bytes_observed']
        if not isinstance(raw, int) or isinstance(raw, bool) or raw < 0:
            raise ValueError('invalid observed raw-cache extent')
        rows.append({'call': index, 'layer': layer, 'cache_bits': bits,
                     'owned_history_bytes_after_call': sum(retained.values()),
                     'history_payload_extent_bytes': previous * packed,
                     'carrier_temporary_bytes': 0 if packed_receiver else previous * values * 9 // 8,
                     'unmodified_raw_cache_bytes_observed': raw})
    summary = case['encoded_history_state']
    maximum = max((row['owned_history_bytes_after_call'] + row['unmodified_raw_cache_bytes_observed'] for row in rows), default=0)
    if (set(retained) != set(encoded_layers) or summary['layers'] != sorted(encoded_layers)
            or summary['retained_payload_bytes_before_context_release'] != sum(retained.values())
            or summary['max_observed_cache_bytes_after_encoded_call'] != maximum
            or summary['native_feature_cache_cleared_after_decode'] is not True):
        raise ValueError('packed state summary or lifecycle differs')
    return rows


def audit_work(report, case, capture, encoded_layers):
    """Reuse the existing geometry/work auditor after explicit source translation.

    Unique current-frame representation fields were checked by audit_state.
    Only those fields are translated to the older padded-source convention.
    Receiver and matrix counters remain untouched and must pass independently.
    """
    translated = deepcopy(case)
    originals = [call for call in capture['calls'] if call['temporal_candidate']]
    if len(originals) != len(case['calls']):
        raise ValueError('full native call coverage required')
    for call, original in zip(translated['calls'], originals):
        if call['layer'] in encoded_layers:
            expected = expected_counts(original, report['settings'])
            call.update({key: value for key, value in expected.items() if key in SOURCE_FIELDS})
    return audit_case(report, translated, capture)


def compare(current, reference, current_arrays, reference_arrays, encoded_layers, capture):
    for report in (current, reference):
        if (report.get('status') != 'complete' or report.get('kind') != 'wan-encoded-history-decoder'
                or report.get('engine', {}).get('dirty', True)
                or not re.fullmatch('[0-9a-f]{64}', report.get('product_library_sha256', ''))):
            raise ValueError('complete native encoded-history reports required')
    identity = tuple(IDENTITY) + ('engine', 'product_library_sha256')
    if any(current.get(key) != reference.get(key) for key in identity):
        raise ValueError('packed history workload or engine differs')
    actual, expected = settings(current), settings(reference)
    allowed = {'cache_bits', 'cache_plain_int8', 'packed_cache_receiver'}
    if (actual['cache_bits'] not in range(2, 9) or expected['cache_bits'] != 8
            or expected['cache_plain_int8'] is not False
            or actual['cache_plain_int8'] != (actual['cache_bits'] == 8)
            or any(actual[key] != 'engine' for key in BACKENDS)
            or actual['source_history'] != 'encoded-frames'
            or {k: v for k, v in actual.items() if k not in allowed} != {k: v for k, v in expected.items() if k not in allowed}):
        raise ValueError('only retained cache precision may change')
    controls = {case['case']: case for case in reference['cases']}
    if len(controls) != len(reference['cases']):
        raise ValueError('duplicate control case')
    seen, results = set(), []
    for case in current['cases']:
        name = case['case']
        if name in seen or name not in controls or case.get('status') != 'complete':
            raise ValueError('complete unique matched cache cases required')
        seen.add(name)
        control = controls[name]
        if control.get('status') != 'complete' or case.get('weight_preparation') != control.get('weight_preparation'):
            raise ValueError('complete matched prepared weights required')
        rows = audit_state(case, encoded_layers, actual['cache_bits'], packed_receiver=actual['packed_cache_receiver'])
        audit_work(current, case, capture, encoded_layers)
        if len(case['calls']) != len(control['calls']):
            raise ValueError('cache call coverage differs')
        for left, right in zip(case['calls'], control['calls']):
            if any(left.get(key) != right.get(key) for key in ('layer', 'input_shape', 'cache_shape', 'output_shape')):
                raise ValueError('native graph geometry differs')
        contrasts = []
        for key in ('raw', 'images'):
            a, b = current_arrays[name][key], reference_arrays[name][key]
            if (a.ndim != 5 or a.shape != b.shape or a.dtype != b.dtype or not np.isfinite(a).all()
                    or (a[:, :, :1] if key == 'raw' else a[:, :1]).tobytes()
                    != (b[:, :, :1] if key == 'raw' else b[:, :1]).tobytes()):
                raise ValueError('video geometry or uncached first-frame output differs')
            contrasts.append({'array': key, 'shape': list(a.shape), 'bit_identical': a.tobytes() == b.tobytes(),
                              'first_frame_bit_identical': True})
        results.append({'case': name, 'arrays': contrasts, 'owned_state': rows})
    if not results:
        raise ValueError('nonempty packed cache comparison required')
    return results


def compare_receivers(current, reference, current_arrays, reference_arrays, encoded_layers, capture):
    """Isolate the packed-reader change; engine/library identities may differ.

    Source closure and native reference identities are verified by the archive
    CLI. Complete operands/work/output equality is required even with a newer
    generic engine. Every other setting and per-call field remains matched.
    """
    for report in (current, reference):
        configuration = settings(report)
        if (report.get('status') != 'complete' or report.get('kind') != 'wan-encoded-history-decoder'
                or report.get('engine', {}).get('dirty', True)
                or not re.fullmatch('[0-9a-f]{40}', report.get('engine', {}).get('commit', ''))
                or not re.fullmatch('[0-9a-f]{64}', report.get('product_library_sha256', ''))
                or any(configuration[key] != 'engine' for key in BACKENDS)):
            raise ValueError('complete pinned native packed/expanded replays required')
    if any(current.get(key) != reference.get(key) for key in IDENTITY):
        raise ValueError('packed receiving workload differs')
    actual, expected = settings(current), settings(reference)
    if (actual['packed_cache_receiver'] is not True or expected['packed_cache_receiver'] is not False
            or actual['source_history'] != 'encoded-frames'
            or {k: v for k, v in actual.items() if k != 'packed_cache_receiver'}
            != {k: v for k, v in expected.items() if k != 'packed_cache_receiver'}):
        raise ValueError('only packed receiving implementation may change')
    controls = {case['case']: case for case in reference['cases']}
    if len(controls) != len(reference['cases']):
        raise ValueError('duplicate expanded receiving control')
    seen, results = set(), []
    for case in current['cases']:
        name = case['case']
        if name in seen or name not in controls or case.get('status') != 'complete':
            raise ValueError('complete unique matched receiving cases required')
        seen.add(name)
        control = controls[name]
        if (control.get('status') != 'complete' or case.get('weight_preparation') != control.get('weight_preparation')
                or case['encoded_history_state'] != control['encoded_history_state']
                or len(case['calls']) != len(control['calls'])):
            raise ValueError('prepared weights, cache state or call coverage differs')
        rows = audit_state(case, encoded_layers, actual['cache_bits'], packed_receiver=True)
        audit_state(control, encoded_layers, actual['cache_bits'])
        audit_work(current, case, capture, encoded_layers)
        audit_work(reference, control, capture, encoded_layers)
        for left, right in zip(case['calls'], control['calls']):
            ignored = {'encoded_history_receiver', 'encoded_history_carrier_temporary_bytes'} if left['layer'] in encoded_layers else set()
            if {k: v for k, v in left.items() if k not in ignored} != {k: v for k, v in right.items() if k not in ignored}:
                raise ValueError('packed reader changed arithmetic, precision, source or receiving work')
        contrasts = []
        for key in ('raw', 'images'):
            a, b = current_arrays[name][key], reference_arrays[name][key]
            if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
                raise ValueError('complete packed receiving output bytes differ')
            contrasts.append({'array': key, 'shape': list(a.shape), 'bit_identical': True})
        results.append({'case': name, 'arrays': contrasts, 'owned_state': rows,
                        'reference_engine': reference['engine'], 'current_engine': current['engine'],
                        'reference_library_sha256': reference['product_library_sha256'],
                        'current_library_sha256': current['product_library_sha256']})
    if not results:
        raise ValueError('nonempty packed receiving comparison required')
    return results
