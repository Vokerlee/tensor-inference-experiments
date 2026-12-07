from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from constrained_winograd_weights import G, recover_spatial
from cross_domain_winograd_digits import (
    action_frontier,
    hybrid,
    paired,
    spatial_work,
    split,
    transform,
)


@pytest.mark.parametrize("bits", [6, 7, 8])
@pytest.mark.parametrize("channels,outputs", [(1, 1), (7, 129), (256, 3)])
def test_exact_required_sparse_computation_matches_direct_integer_convolution(
    bits, channels, outputs
):
    rng = np.random.default_rng(channels + bits)
    q = 4 * rng.integers(-10, 11, (outputs, channels, 3, 3), dtype=np.int64)
    u = (G @ q @ G.T).astype(np.int8)
    np.testing.assert_array_equal(recover_spatial(u), q)
    x = rng.integers(-8128, 8129, (2, channels, 4, 4), dtype=np.int32)
    expected = np.empty((2, outputs, 2, 2), np.int64)
    for p in range(2):
        for r in range(2):
            expected[:, :, p, r] = np.einsum(
                "mcij,ocij->mo", x[:, :, p : p + 3, r : r + 3].astype(np.int64), q
            )
    actual = hybrid(x, u, bits=bits)
    np.testing.assert_array_equal(actual, expected)


def test_balanced_low6_F2_transform_always_fits_one_full_signed_byte():
    # Each output is a four-term linear form. Enumerate all65536 endpoint
    # assignments, including sum/sum minimum-128 and mixed-sign extrema126.
    masks = ((np.arange(65536, dtype=np.uint32)[:, None] >> np.arange(16)) & 1).astype(
        np.int32
    )
    x = np.where(masks, -32, 31).reshape(-1, 1, 4, 4).astype(np.int32)
    t = transform(x)
    assert t.min() == -128 and t.max() == 126


def test_spatial_incidence_counts_are36_not144_and_nonunit_cost_is_separate():
    x = np.ones((2, 7, 4, 4), np.int32)
    w = spatial_work(x)
    assert w["source_high_values"] == 2 * 7 * 16
    assert w["sparse_weight_row_uses"] == 2 * 7 * 36
    assert w["sparse_coefficient_vector_multiplies"] == 0
    assert spatial_work(3 * x)["sparse_coefficient_vector_multiplies"] == 2 * 7 * 36


def test_same_zero_source_has_no_array_or_sparse_work_in_any_control():
    r = action_frontier(np.zeros((3, 7, 4, 4), np.int32))
    assert len(r["baseline"]) == 8 and len(r["hybrid"]) == 24
    for case in r["baseline"] + [c["main"] for c in r["hybrid"]]:
        w = case.get("work", case)
        assert (
            w["low_array_vectors"]
            == w["high_array_vectors"]
            == w["sparse_weight_row_uses"]
            == 0
        )


@pytest.mark.parametrize("bits", [6, 7, 8])
def test_paired_uses_actual_spatial_inverse_and_matches_each_filter_separately(bits):
    rng = np.random.default_rng(bits)
    q = 4 * rng.integers(-10, 11, (31, 3, 3), dtype=np.int64)
    u = (G @ q @ G.T).astype(np.int8)
    x = rng.integers(-8128, 8129, (31, 4, 4), dtype=np.int32)
    expected = np.empty((31, 2, 2), np.int64)
    for p in range(2):
        for r in range(2):
            expected[:, p, r] = np.sum(
                x[:, p : p + 3, r : r + 3].astype(np.int64) * q, axis=(1, 2)
            )
    np.testing.assert_array_equal(paired(x, u, bits=bits), expected)
    low, high = split(x, bits)
    np.testing.assert_array_equal(low + (high << bits), x)
