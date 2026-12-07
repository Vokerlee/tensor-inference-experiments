from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from endpoint_affine_refinement import prepare
from endpoint_projection_product import multiply


def source():
    x = np.full((1, 5, 256), 200, np.float32)
    x[0, 0, :2] = 510
    x[0, 1] = -x[0, 0]
    x[0, 2] = 0
    x[0, 2, 0] = 255
    x[0, 3] = 0
    x[0, 4] = -1000
    return prepare(x, endpoint_provider="header")


def test_coexisting_offsets_sparse_high_and_large_integer_merge():
    selected = source()
    w = np.full((1, 256, 128), -128, np.int8)
    part, integer, work = multiply(selected, w)
    direct = selected.full_codes().astype(np.int64) @ w.astype(np.int64)
    np.testing.assert_array_equal(integer, direct)
    np.testing.assert_array_equal(
        part, direct.astype(np.float32) * selected.steps[..., None]
    )
    assert integer[0, 4].min() > 2**23
    assert work["coexisting_offset_high_vectors"] == 2
    assert work["maximum_sparse_coefficient"] == 2
    assert work["matrix_high_vectors"] == 0
    np.testing.assert_array_equal(integer[0, 3], 0)


def test_zero_weights_and_zero_sum_columns_change_only_relevant_services():
    selected = source()
    zero = np.zeros((1, 256, 128), np.int8)
    _, integer, work = multiply(selected, zero)
    np.testing.assert_array_equal(integer, 0)
    assert (
        work["matrix_low_vectors"]
        == work["offset_correction_vectors"]
        == work["padded_vector_correction_steps"]
        == 0
    )
    balanced = zero.copy()
    balanced[:, :128] = 1
    balanced[:, 128:] = -1
    _, _, work = multiply(selected, balanced)
    assert work["offset_correction_vectors"] == 0
    assert work["padded_vector_correction_steps"] > 0


def test_degree_overflow_is_rejected_before_receiving_product():
    selected = source()
    high = selected.high.copy()
    high[0, 3, :5] = 1
    with pytest.raises(ValueError, match="degree4"):
        multiply(replace(selected, high=high), np.ones((1, 256, 128), np.int8))
