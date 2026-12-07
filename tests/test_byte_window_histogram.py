from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from byte_window_histogram import histogram, choose


@pytest.mark.parametrize("k", [1, 8, 64, 256])
def test_complete_histogram_matches_literal_all_useful_windows(k):
    codes = np.random.default_rng(k).integers(0, 512, (7, k), dtype=np.int32)
    prefix, anchors, degree = histogram(codes)
    for row, q in enumerate(codes):
        oracle = [
            np.count_nonzero((q < first) | (q >= first + 256)) for first in range(257)
        ]
        assert degree[row] == min(oracle)
        assert anchors[row] == int(np.argmin(oracle))
        assert prefix[row, -1] == k


def test_center_work_and_floating_restoration_are_not_the_same_cost():
    row = np.tile(np.array([255, 256], np.int32), 128)
    row[:2] = [0, 511]
    prefix, _, _ = histogram(row[None])
    plain = choose(prefix, np.array([256]), limit=4, family="header")
    floating = choose(prefix, np.array([256]), limit=4, family="header", floating=True)
    assert plain["high_vectors"] == floating["high_vectors"] == 0
    assert plain["nonzero_integer_center_vectors"] == 0
    assert floating["nonzero_integer_center_vectors"] == 1
    assert (
        plain["floating_offset_vectors"] == 0
        and floating["floating_offset_vectors"] == 1
    )
    assert plain["signed_index_bits"] == 18


def test_extended_limits_keep_their_weight_read_costs():
    row = np.full(256, 200, np.int32)
    row[:12] = 511
    prefix, _, _ = histogram(row[None])
    small = choose(prefix, np.array([0]), limit=4, family="binary")
    large = choose(prefix, np.array([0]), limit=16, family="binary")
    assert small["high_vectors"] == 1 and small["sparse_weight_rows"] == 0
    assert large["high_vectors"] == 0 and large["sparse_weight_rows"] == 12
    assert large["sparse_vector_adds"] == 11


@pytest.mark.parametrize("limit", [0, 1, 2, 4, 8, 16, 32, 64])
def test_saturating_candidate_counters_include_overflow_state(limit):
    prefix, _, _ = histogram(np.full((3, 256), 200, np.int32))
    result = choose(prefix, np.full(3, 200), limit=limit, family="header")
    width = result["additional_source_counter_bits"] // 6
    assert 2**width >= limit + 2  # 0..limit plus the rejected overflow state.
    assert width == 1 or 2 ** (width - 1) < limit + 2
