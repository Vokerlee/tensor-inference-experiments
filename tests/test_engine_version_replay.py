"""A new engine binary cannot conceal a workload, counter or signed-zero change."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from engine_version_replay import compare


def witness():
    reference = {'status': 'complete', 'kind': 'test', 'settings': {
        'product_backend': 'engine', 'source_encoder_backend': 'engine', 'source_receiver_backend': 'engine'},
        'engine': {'commit': 'a' * 40, 'dirty': False}, 'product_library_sha256': 'b' * 64,
        'cases': [{'case': 'a8', 'status': 'complete', 'calls': [{'vectors': 10}]}]}
    current = deepcopy(reference)
    current['engine']['commit'] = 'c' * 40
    current['product_library_sha256'] = 'd' * 64
    arrays = {'a8': {key: np.zeros((2, 3), dtype=np.float32) for key in ('raw', 'images')}}
    return current, reference, arrays


def test_library_and_engine_versions_can_change_with_exact_outputs_and_counters():
    current, reference, arrays = witness()
    assert compare(current, reference, arrays, arrays)[0]['strict_call_ledgers'] == 1


@pytest.mark.parametrize('change', ['counter', 'output', 'setting', 'dirty', 'weight', 'state', 'duplicate'])
def test_engine_updates_cannot_hide_other_changes(change):
    current, reference, arrays = witness()
    output = deepcopy(arrays)
    if change == 'counter':
        current['cases'][0]['calls'][0]['vectors'] -= 1
    elif change == 'output':
        output['a8']['raw'][0, 0] = -0.
    elif change == 'setting':
        current['settings']['tile_batch'] = 7
    elif change == 'dirty':
        current['engine']['dirty'] = True
    elif change in ('weight', 'state'):
        current['cases'][0]['weight_preparation' if change == 'weight' else 'encoded_history_state'] = {'changed': True}
    else:
        current['cases'].append(current['cases'][0])
    with pytest.raises(ValueError):
        compare(current, reference, output, arrays)
