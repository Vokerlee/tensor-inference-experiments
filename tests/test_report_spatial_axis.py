"""Full spatial coverage and independent K-padding geometry are required."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from report_spatial_axis import audit_calls


def test_spatial_ledger_rejects_missing_call_and_wrong_padding_count():
    report = {'settings': {'count': 1}, 'eligible_layers': ['conv']}
    row = {'layer': 'conv', 'input_index': 0, 'input_shape': [1, 128, 5, 3], 'output_shape': [1, 3, 5, 3],
           'K': 256, 'N': 128, 'axis': 'vertical', 'k_order': 'horizontal-tap-channel',
           'algorithm': 'two-tap', 'minimum_bits': 8, 'force_direct': False,
           'axis_direct_geometric_partial_vectors': 90, 'unsplit_im2col_geometric_partial_vectors': 75,
           'source_values_max_observed': (4 * 6 + 3 * 3) * 3 * 128,
           'source_plan_row_k_groups': 12, 'algorithm_row_k_n_groups': {'four': 0, 'five': 8, 'direct': 10},
           'fast_rows_k_n_groups': 8, 'direct_rows_k_n_groups': 10,
           'integer_partial_vectors': 80, 'direct_reuse_partial_vectors': 85}
    case = {'case': 'five-auto', 'calls': [row]}
    assert len(audit_calls(report, case)) == 1
    row['unsplit_im2col_geometric_partial_vectors'] = 90
    with pytest.raises(ValueError, match='geometry count'):
        audit_calls(report, case)
    case['calls'] = []
    with pytest.raises(ValueError, match='incomplete'):
        audit_calls(report, case)


def test_factored_ledger_rejects_normalized_rows_outside_four_product_path():
    report = {'settings': {'count': 1}, 'eligible_layers': ['conv']}
    row = {'layer': 'conv', 'input_index': 0, 'input_shape': [1, 128, 5, 3], 'output_shape': [1, 3, 5, 3],
           'K': 256, 'N': 128, 'axis': 'vertical', 'k_order': 'horizontal-tap-channel',
           'algorithm': 'factored', 'minimum_bits': 8, 'force_direct': False,
           'axis_direct_geometric_partial_vectors': 90, 'unsplit_im2col_geometric_partial_vectors': 75,
           'source_values_max_observed': (4 * 6 + 3 * 3) * 3 * 128,
           'source_plan_row_k_groups': 12, 'algorithm_row_k_n_groups': {'four': 4, 'five': 4, 'direct': 10},
           'fast_rows_k_n_groups': 8, 'direct_rows_k_n_groups': 10,
           'integer_partial_vectors': 80, 'direct_reuse_partial_vectors': 85,
           'factored_four_rows_k_n_groups': 4}
    case = {'case': 'factored-auto', 'calls': [row]}
    assert len(audit_calls(report, case)) == 1
    row['factored_four_rows_k_n_groups'] = 5
    with pytest.raises(ValueError, match='factored transform row'):
        audit_calls(report, case)
