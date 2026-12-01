"""Reject convincing but confounded or incomplete backend comparisons."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from backend_replay import compare


def witness():
    reference = {'status': 'complete', 'kind': 'decoder', 'settings': {'K': 256, 'share_source_ranges': True},
                 'cases': [{'case': 'a8', 'status': 'complete', 'calls': [{'integer_partial_vectors': 21}]}]}
    actual = deepcopy(reference)
    actual['settings']['product_backend'] = 'engine'
    actual['engine'] = {'dirty': False, 'commit': '1234'}
    actual['product_library_sha256'] = 'a' * 64
    arrays = {'a8': {'raw': np.zeros((1, 3), dtype=np.float32), 'images': np.zeros((1, 3), dtype=np.uint8)}}
    return actual, reference, arrays


def test_legacy_backend_default_and_case_subset_preserve_strict_comparison():
    actual, reference, arrays = witness()
    reference['settings']['cases'] = ['a8', 'other']
    actual['settings']['cases'] = ['a8']
    assert len(compare(actual, reference, arrays, arrays)) == 2


@pytest.mark.parametrize('corruption', ['observer', 'counter', 'coverage', 'library', 'signed-zero'])
def test_backend_witness_rejects_confounds_even_when_metrics_could_agree(corruption):
    actual, reference, arrays = witness()
    changed = deepcopy(arrays)
    if corruption == 'observer':
        actual['settings']['share_source_ranges'] = False
    elif corruption == 'counter':
        actual['cases'][0]['calls'][0]['integer_partial_vectors'] -= 1
    elif corruption == 'coverage':
        actual['cases'][0]['calls'] = []
    elif corruption == 'library':
        del actual['product_library_sha256']
    else:
        changed['a8']['raw'][0, 0] = -0.0
    with pytest.raises(ValueError):
        compare(actual, reference, changed, arrays)


def test_native_receiver_reports_its_additional_index_capacity_without_ignoring_arithmetic_changes():
    actual, reference, arrays = witness()
    actual['settings']['source_receiver_backend'] = 'engine'
    row = actual['cases'][0]['calls'][0]
    row.update(producer_receiver_backend='engine', receiver_cell_index_bytes_materialized=128)
    result = compare(actual, reference, arrays, arrays)
    assert result[0]['implementation_capacity_bytes']['receiver_cell_index_bytes_materialized'] == {
        'reference': 0, 'current': 128}
    row['integer_partial_vectors'] = 20
    with pytest.raises(ValueError, match='arithmetic'):
        compare(actual, reference, arrays, arrays)
