"""A corrupted packed capacity, fallback or history lifetime must be rejected."""

from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_encoded_history_replay import witness
from packed_history_audit import audit_state


def packed_witness():
    current, _, _ = witness()
    case = deepcopy(current['cases'][0])
    call = case['calls'][0]
    call.update(encoded_cache_requested_bits=4, encoded_history_packed_frames=0,
                encoded_history_carrier_temporary_bytes=0, encoded_cache_packed_frames_retained=1,
                encoded_cache_source9_fallback_frames_retained=0, encoded_history_bytes_retained=280)
    case['encoded_history_state'].update(retained_payload_bytes_before_context_release=280,
                                       max_observed_cache_bytes_after_encoded_call=280)
    return case


def test_packed_owned_state_includes_headers_and_no_full_precision_parent():
    rows = audit_state(packed_witness(), ['block.conv1'], 4)
    assert rows[0]['owned_history_bytes_after_call'] == 512 * 4 // 8 + 24


@pytest.mark.parametrize('field', ['encoded_history_bytes_retained', 'producer_source_values',
                                  'encoded_history_carrier_temporary_bytes', 'raw_bf16_history_retained_values',
                                  'encoded_cache_source9_fallback_frames_retained', 'encoded_cache_requested_bits'])
def test_corrupt_source_or_packed_format_is_rejected(field):
    case = packed_witness()
    case['calls'][0][field] += 1
    with pytest.raises(ValueError):
        audit_state(case, ['block.conv1'], 4)


def test_false_lifetime_and_missing_encoded_layer_are_rejected():
    case = packed_witness()
    case['calls'][0]['cache_shape'] = [1, 32, 1, 4, 4]
    with pytest.raises(ValueError):
        audit_state(case, ['block.conv1'], 4)
    with pytest.raises(ValueError):
        audit_state(packed_witness(), ['block.conv1', 'missing.conv2'], 4)


def test_native_receiver_requires_zero_carrier_capacity_and_an_explicit_mode():
    case = packed_witness()
    with pytest.raises(ValueError):
        audit_state(case, ['block.conv1'], 4, packed_receiver=True)
    case['calls'][0]['encoded_history_receiver'] = 'packed-native'
    assert audit_state(case, ['block.conv1'], 4, packed_receiver=True)[0]['carrier_temporary_bytes'] == 0
    with pytest.raises(ValueError):
        audit_state(case, ['block.conv1'], 4)


def test_ordinary_int8_state_has_no_continuation_byte_cost():
    case = packed_witness()
    size = 512 + 24
    case['calls'][0].update(encoded_cache_requested_bits=8, encoded_history_bytes_retained=size)
    case['encoded_history_state'].update(retained_payload_bytes_before_context_release=size,
                                       max_observed_cache_bytes_after_encoded_call=size)
    assert audit_state(case, ['block.conv1'], 8)[0]['owned_history_bytes_after_call'] == size
