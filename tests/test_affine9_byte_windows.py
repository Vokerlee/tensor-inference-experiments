from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine9_byte_windows import recode, select
from fine_center_oracle import admit


def test_every_unsigned9_value_and_center_preserves_integer_products():
    codes = np.arange(512, dtype=np.int32).reshape(2, 256)
    weights = np.random.default_rng(42).integers(-128, 128, (256, 7), dtype=np.int16)
    zero = np.array([0, 511], np.int16)
    target = (codes.astype(np.int64) - zero[:, None]) @ weights.astype(np.int64)
    low = []
    for mode in range(3):
        lower, higher, anchor = recode(codes, np.full(2, mode, np.uint8))
        low.append(lower)
        actual = (
            lower.astype(np.int64) @ weights
            + 256 * (higher.astype(np.int64) @ weights)
            + (anchor - zero)[:, None] * weights.sum(0, dtype=np.int64)
        )
        np.testing.assert_array_equal(actual, target)
    np.testing.assert_array_equal(
        low[2].view(np.uint8), low[0].view(np.uint8) ^ np.uint8(128)
    )
    _, high, _ = recode(codes, np.full(2, 2, np.uint8))
    np.testing.assert_array_equal(high, (codes >> 8) + ((codes & 255) >= 128) - 1)


def test_middle_window_removes_a_dense_high_without_free_descriptors():
    row = np.tile(np.array([255, 256], np.int32), 128)
    row[0], row[1] = 0, 511
    codes = np.stack([row, np.full(256, 0, np.int32), np.full(256, 511, np.int32)])
    record = select(codes, limit=4, panels=9)
    assert record["formats"] == [2, 0, 1]
    assert record["baseline"]["high_array_vectors"] == 9
    assert record["candidate"]["high_array_vectors"] == 0
    assert record["candidate"]["sparse_weight_row_reads"] == 18
    assert record["candidate"]["sparse_index_bits"] == 18
    assert record["candidate"]["additional_middle_selector_bits"] == 3
    assert record["candidate"]["byte_aligned_sparse_index_bytes"] == 4
    assert record["candidate"]["center_scalar_updates"] == 2


def test_wide_rows_keep_the_original_route_and_zero_rows_do_not_switch_on_ties():
    codes = np.stack([np.arange(256, dtype=np.int32) * 2, np.zeros(256, np.int32)])
    for limit in (0, 1, 2, 4):
        result = select(codes, limit=limit)
        assert result["formats"] == [0, 0]
        assert result["candidate"]["high_array_vectors"] == 1
        assert result["candidate"]["middle_rows"] == 0


@pytest.mark.parametrize("k", [8, 64, 256])
def test_existing_complete_oracle_bounds_all_three_fixed_windows(k):
    rng = np.random.default_rng(k)
    codes = rng.integers(0, 512, (6, k), dtype=np.int32)
    oracle = admit((codes - 256)[None])
    for mode in range(3):
        _, high, _ = recode(codes, np.full(6, mode, np.uint8))
        degree = np.count_nonzero(high, axis=1)
        assert np.all(oracle.degrees[0] <= np.minimum(degree, 5))
    # Independent exhaustive center scan, including the -256 endpoint.
    for row in range(len(codes)):
        q = codes[row] - 256
        valid = [
            np.count_nonzero((q - c < -128) | (q - c > 127))
            for c in range(-383, 384)
            if q.max() - c <= 383 and q.min() - c >= -384
        ]
        assert oracle.degrees[0, row] == min(5, min(valid))
