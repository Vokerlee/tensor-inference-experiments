from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from post_precision_coverage import encoded, packets, route_statistics, split


def test_nibble_reconstructs_full_symmetric_i8_including_positive_escape8():
    q = np.arange(-127, 128, dtype=np.int32).reshape(1, 1, 255)
    lo, hi = split(q, 16)
    np.testing.assert_array_equal(lo.astype(np.int32) + 16 * hi.astype(np.int32), q)
    assert hi.max() == 8 and lo.min() == -8 and lo.max() == 7
    with pytest.raises(ValueError):
        split(q + 1, 16)


def test_sparse_packets_retain_negative_coefficients_and_full_degree_counters():
    high = np.zeros((1, 3, 256), np.int8)
    high[0, 0, [0, 1]] = [-1, 2]
    high[0, 1, :9] = 1
    p = packets(high)
    assert p["high_degree"].tolist() == [[2, 9, 0]]
    assert p["sparse_rows"].tolist() == [0] and p["sparse_offsets"].tolist() == [0, 2]
    assert p["sparse_indices"].tolist() == [0, 1] and p["sparse_values"].tolist() == [
        -1,
        2,
    ]


def test_burst_model_shares_adjacent_rows_but_charges_padded_output_panel():
    low = np.ones((1, 2, 256), np.int8)
    high = np.zeros_like(low)
    high[0, 0, [0, 1]] = 1
    high[0, 1, [1, 2]] = 1
    _, r = route_statistics(low, high, panels=3)
    s = r["routes"][1]
    assert s["eligible_high_vectors"] == 6 and s["padded_vector_steps"] == 12
    assert s["conditional_aligned_burst_read_bytes"] == {
        "64": 1536,
        "128": 1536,
        "256": 2304,
    }
    assert sum(s["high_index_histogram"]) == 12
    assert sum(s["first_high_index_histogram"]) == 6


def test_old_post_encoders_have_expected_balanced_high_ranges():
    v = np.linspace(-3, 4, 256, dtype=np.float32).reshape(1, 1, 256)
    for precision, maximum in ((8, 0), (9, 1), (10, 2), (8191, 32), (32639, 127)):
        e = encoded(v, precision)
        lo, hi = split(e.codes, 256)
        assert np.abs(hi.astype(np.int32)).max() <= maximum
        np.testing.assert_array_equal(
            lo.astype(np.int32) + 256 * hi.astype(np.int32), e.codes
        )
