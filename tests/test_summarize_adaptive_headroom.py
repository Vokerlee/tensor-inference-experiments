from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_adaptive_headroom import correction_counts


def test_sparse_counts_include_weight_rows_padding_and_exclude_fallback():
    vectors = np.array([[4], [3]], np.int64)
    high = np.array([[[1], [8]], [[2], [0]], [[0], [4]]], np.int64)
    maxima = np.where(high > 0, 127, 0)
    mask = np.array([[True], [False]])
    result = correction_counts(vectors, high, maxima, mask, panels=3)
    assert result[0] == dict(
        threshold=1,
        original_matrix_vectors=12,
        removed_high_matrix_vectors=3,
        remaining_matrix_vectors=9,
        padded_vector_correction_steps=3,
        rhs_row_read_bytes=384,
        removed_array_operand_and_result_bytes=2304,
        padded_scalar_integer_multiply_adds=384,
        maximum_correction_coefficient=127,
    )
    assert result[1]["removed_high_matrix_vectors"] == 6
    assert result[1]["padded_vector_correction_steps"] == 9
    assert result[3]["padded_vector_correction_steps"] == 9


def test_empty_eligibility_has_no_claimed_savings_or_coefficient():
    vector = np.ones((2, 1), np.int64)
    high = np.ones((16, 2, 1), np.int64)
    result = correction_counts(vector, high, high, np.zeros((2, 1), bool), panels=1)
    assert all(
        r["removed_high_matrix_vectors"] == r["maximum_correction_coefficient"] == 0
        for r in result
    )
