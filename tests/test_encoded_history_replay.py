"""Owned-cache counts must not conceal precision, scope or full-output changes."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from encoded_history_replay import compare, SCOPE


def witness():
    common = {'layer': 'block.conv1', 'input_shape': [1, 32, 1, 4, 4], 'cache_shape': None,
              'output_shape': [1, 17, 1, 4, 4], 'producer_cell_channels': 32,
              'integer_partial_vectors': 21, 'selected_precision_row_k_n_groups': {'8-direct': 2}}
    def producer(values, headers, scope):
        size = values + values // 8 + headers
        return {'producer_source_values': values, 'producer_observed_cells': values // 32,
                'producer_code_bytes': values, 'producer_continuation_bytes': values // 8,
                'producer_header_bytes': headers, 'producer_payload_bytes': size,
                'producer_bf16_bytes_equivalent': values * 2, 'producer_scope': scope,
                'activation_groups_observed': values // 32, 'source_values_max_observed': values,
                'source_cell_groups_observed': values // 32, 'source_payload_bytes': size,
                'source_bf16_bytes_equivalent': values * 2, 'source_byte_scope': scope}
    original = {**common, **producer(3456, 162, 'padded')}
    actual = {**common, **producer(512, 24, SCOPE), 'encoded_history_frames_read': 0,
              'encoded_history_payload_bytes_read': 0, 'encoded_current_payload_bytes': 600,
              'encoded_cache_copy_write_bytes': 0, 'raw_bf16_history_retained_values': 0,
              'unmodified_raw_cache_bytes_observed': 0, 'encoded_history_bytes_retained': 600,
              'encoded_history_slots_observed': 1}
    raw_layer = {**original, 'layer': 'conv_out'}
    config = {'temporal_algorithm': 'two-tap', 'product_backend': 'engine',
              'source_encoder_backend': 'engine', 'source_receiver_backend': 'engine'}
    reference = {'status': 'complete', 'kind': 'wan-five-product-decoder', 'settings': config,
                 'engine': {'dirty': False, 'commit': 'e' * 40}, 'product_library_sha256': 'a' * 64,
                 'cases': [{'case': 'a8', 'status': 'complete', 'calls': [original, raw_layer]}]}
    current = deepcopy(reference)
    current['kind'] = 'wan-encoded-history-decoder'
    current['settings']['source_history'] = 'encoded-frames'
    current['cases'][0]['calls'][0] = actual
    current['cases'][0]['encoded_history_state'] = {'layers': ['block.conv1'],
        'retained_payload_bytes_before_context_release': 600, 'native_feature_cache_cleared_after_decode': True,
        'max_observed_cache_bytes_after_encoded_call': 600}
    arrays = {'a8': {'raw': np.zeros((2, 3), dtype=np.float32), 'images': np.zeros((2, 3), dtype=np.float32)}}
    return current, reference, arrays


def test_exact_outputs_and_owned_state_are_checked_separately_from_raw_buffers():
    current, reference, arrays = witness()
    rows = compare(current, reference, arrays, arrays, ['block.conv1'])
    assert len(rows) == 2
    assert rows[0]['encoded_call_ledgers'][0]['owned_history_bytes_after_call'] == 600


@pytest.mark.parametrize('change', ['precision', 'source', 'state', 'raw-history', 'raw-layer', 'coverage', 'output', 'library'])
def test_cache_change_allowlist_rejects_confounds(change):
    current, reference, arrays = witness()
    outputs = deepcopy(arrays)
    call = current['cases'][0]['calls'][0]
    if change == 'precision':
        call['integer_partial_vectors'] -= 1
    elif change == 'source':
        call['source_payload_bytes'] -= 1
    elif change == 'state':
        call['encoded_history_bytes_retained'] += 1
    elif change == 'raw-history':
        call['raw_bf16_history_retained_values'] = 1
    elif change == 'raw-layer':
        current['cases'][0]['calls'][1]['source_values_max_observed'] -= 1
    elif change == 'coverage':
        current['cases'][0]['calls'].pop()
    elif change == 'output':
        outputs['a8']['raw'][0, 0] = -0.0
    else:
        current['product_library_sha256'] = 'changed'
    with pytest.raises(ValueError):
        compare(current, reference, outputs, arrays, ['block.conv1'])
