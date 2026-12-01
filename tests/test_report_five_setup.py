"""A schedule changes weight loading, not measured numerical work."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from report_five_setup import extra_weight_capacity, scenario


def test_reload_schedule_counts_tail_rows_k_padding_n_and_native_singletons():
    call = {'input_shape': [1, 32, 3, 5, 7], 'output_shape': [1, 129, 3, 5, 7],
            'direct_reuse_partial_vectors': 100, 'integer_partial_vectors': 90}
    assert extra_weight_capacity(call, 64) == 1 * 1 * 2 * 2 * 32768
    assert extra_weight_capacity(call, 32) == 1 * 2 * 2 * 2 * 32768
    once, twice = scenario([call], 64), scenario([call], 32)
    assert once['saved_vectors'] == twice['saved_vectors'] == 10
    assert twice['extra_RHS_capacity_bytes_full_reload'] == 2 * once['extra_RHS_capacity_bytes_full_reload']
    call['output_shape'][2] = 1
    assert extra_weight_capacity(call, 32) == 0
    assert scenario([call], 32)['break_even_RHS_energy_per_byte_over_LHS'] is None
    with pytest.raises(ValueError):
        extra_weight_capacity(call, 0)
