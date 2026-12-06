from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_sparse_sign_extension import work_counts


def test_logical_traffic_distinguishes_padding_actual_columns_and_zero_rows():
    low = np.array([[[1, -1, 0], [0, 0, 0]]], np.int8)
    flags = np.array([[[False, True, False], [False, False, False]]])
    weight = np.ones((1, 3, 129), np.int8)
    counts = work_counts(low, flags, weight)
    assert counts == dict(
        low_matrix_vectors=2,
        source_metadata_bytes_per_n_panel=12,
        padded_low_input_bytes_per_n_panel=512,
        overflow_flag_bits_per_n_panel=512,
        correction_opportunities_padded=256,
        correction_opportunities_actual=129,
        correction_nonzero_weight_products=129,
        native9_same_code_packed_input_bytes_per_n_panel=576,
        native_mixed8_9_same_code_packed_input_bytes_per_n_panel=576,
    )
    weight[:, :, 128:] = 0
    counts = work_counts(low, flags, weight)
    assert counts["low_matrix_vectors"] == 1
    assert counts["correction_nonzero_weight_products"] == 128
