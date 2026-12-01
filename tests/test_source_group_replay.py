"""Changing group size must not hide a changed observer policy or output."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from source_group_replay import compare


def witness():
    config = {'producer_maximum_group': 256, 'source_codec': 'continuation9',
              'source_placement': 'producer', 'source_header_format': 'class12'}
    reference = {'status': 'complete', 'settings': config,
                 'cases': [{'case': 'a8', 'status': 'complete', 'calls': [
                     {'integer_partial_vectors': 21, 'producer_header_bytes': 3}]}]}
    current = deepcopy(reference)
    current['settings']['producer_maximum_group'] = 128
    current['cases'][0]['calls'][0]['producer_header_bytes'] = 6
    arrays = {'a8': {'raw': np.zeros((2, 3), dtype=np.float32), 'images': np.zeros((2, 3), dtype=np.uint8)}}
    return current, reference, arrays


def test_representation_change_keeps_complete_outputs_and_numerical_contract():
    current, reference, arrays = witness()
    rows = compare(current, reference, arrays, arrays)
    assert len(rows) == 2
    assert rows[0]['call_representation_changes'][0]['changes']['producer_header_bytes'] == {'reference': 3, 'current': 6}


@pytest.mark.parametrize('change', ['precision', 'counter', 'output', 'library', 'coverage'])
def test_representation_allowlist_does_not_hide_unrelated_changes(change):
    current, reference, arrays = witness()
    outputs = deepcopy(arrays)
    if change == 'precision':
        current['settings']['headroom_minimum'] = 6
    elif change == 'counter':
        current['cases'][0]['calls'][0]['integer_partial_vectors'] -= 1
    elif change == 'output':
        outputs['a8']['raw'][0, 0] = -0.0
    elif change == 'library':
        current['product_library_sha256'] = 'changed'
    else:
        current['cases'][0]['calls'] = []
    with pytest.raises(ValueError):
        compare(current, reference, outputs, arrays)
