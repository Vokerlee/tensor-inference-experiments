from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from activation_high_correction import multiply


@pytest.mark.parametrize("threshold", [0, 1, 2, 4, 8])
def test_sparse_dense_and_zero_rows_match_independent_int64_with_panel_tail(threshold):
    rng = np.random.default_rng(42)
    low = rng.integers(-128, 128, size=(2, 16, 256), dtype=np.int32)
    high = np.zeros_like(low)
    for row in range(16):
        high[:, row, : min(row, 9)] = rng.integers(-126, 127, size=(2, min(row, 9)))
    lhs = low + 256 * high
    lhs[:, 0] = 0
    rhs = rng.integers(-128, 128, size=(2, 256, 269), dtype=np.int8)
    rhs[1, :, 128:256] = 0
    actual, ledger = multiply(lhs, rhs, threshold=threshold)
    expected = lhs.astype(np.int64) @ rhs.astype(np.int64)
    np.testing.assert_array_equal(
        actual.view(np.uint32), expected.astype(np.float32).view(np.uint32)
    )
    assert ledger["prepared_weight_panels"] == 5
    assert (
        ledger["issued_vectors"] + ledger["sparse_correction_vectors"]
        == multiply(lhs, rhs, threshold=0)[1]["issued_vectors"]
    )
    assert (
        ledger["rhs_row_read_bytes"] == 128 * ledger["padded_vector_correction_steps"]
    )


def test_accumulate_high_before_merging_low_avoids_premature_rounding():
    # Large cancelling corrections expose shifted-term accumulation in LOW.
    lhs = np.full((1, 1, 256), 127, np.int32)
    lhs[0, 0, :8] = [32639] * 4 + [-32385] * 4
    lhs[0, 0, -1] = 126
    rhs = np.full((1, 256, 1), 127, np.int8)
    actual, _ = multiply(lhs, rhs, threshold=8)
    expected = (lhs.astype(np.int64) @ rhs.astype(np.int64)).astype(np.float32)
    np.testing.assert_array_equal(actual, expected)
    wrong = np.float32((256 * 127 - 1) * 127)
    for high in [127] * 4 + [-127] * 4:
        wrong += np.float32(high * 127 * 256)
    assert wrong != expected[0, 0, 0]


def test_degree_one_sign_shift_domain_and_invalid_ranges():
    lhs = np.zeros((1, 5, 256), np.int32)
    lhs[0, :, 3] = [-512, -256, 0, 256, 512]
    rhs = np.full((1, 256, 128), -128, np.int8)
    value, work = multiply(lhs, rhs, threshold=1)
    np.testing.assert_array_equal(
        value, (lhs.astype(np.int64) @ rhs.astype(np.int64)).astype(np.float32)
    )
    assert work["maximum_sparse_coefficient"] == 2
    assert work["issued_vectors"] == 0 and work["sparse_correction_vectors"] == 4
    with pytest.raises(ValueError):
        multiply(lhs, rhs, threshold=3)
    lhs[0, 0, 0] = 32767
    with pytest.raises(ValueError):
        multiply(lhs, rhs, threshold=1)
