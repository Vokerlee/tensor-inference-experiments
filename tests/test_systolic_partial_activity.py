from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from systolic_partial_activity import prefix, stream, transitions


def test_zero_products_still_forward_a_nonzero_partial_through_padding():
    codes = np.array([[1, 0, 0, 0]], np.int8)
    weights = np.array([[3], [0], [0], [0]], np.int8)
    front, live = prefix(codes, weights, lanes=1, placement="front")
    back, _ = prefix(codes, weights, lanes=1, placement="back")
    assert live == 1
    assert np.count_nonzero(front[:, :-1]) == 255
    assert np.count_nonzero(back[:, :-1]) == 3
    np.testing.assert_array_equal(front[:, -1], back[:, -1])


def test_adjacent_dual_lanes_change_hops_but_not_integer_dot():
    codes = np.array([[1, -1, 1, -1]], np.int8)
    weights = np.array([[127], [-128], [3], [-5]], np.int8)
    for placement in ("front", "back"):
        single, _ = prefix(codes, weights, lanes=1, placement=placement)
        dual, _ = prefix(codes, weights, lanes=2, placement=placement)
        assert single[0, -1, 0] == dual[0, -1, 0] == 263
        np.testing.assert_array_equal(dual, single[:, 1::2])


def test_temporal_transitions_are_not_spatial_partial_differences():
    values = np.array([[[1], [3]], [[1], [3]]], np.int32)
    assert transitions(values) == dict(
        adjacent_xor_bits=0, zero_start_xor_bits=3, zero_end_xor_bits=3
    )
    assert transitions(np.array([0, -1, 0], np.int32))["adjacent_xor_bits"] == 64


def test_batched_coalescing_charges_more_live_partial_storage():
    low = np.ones((3, 128, 128), np.int32)
    high = np.ones_like(low)
    mask = np.array([True, True, True])
    selected = np.array([True, False, True])
    arguments = dict(
        low=low, high=high, low_present=mask, high_present=selected, order=(0, 1, 2)
    )
    interleaved = stream(**arguments, schedule="interleaved")
    batched = stream(**arguments, schedule="batched")
    only = stream(**arguments, schedule="low-only")
    assert interleaved["tokens"] == batched["tokens"] == 5
    assert only["tokens"] == 3
    assert interleaved["coalescing_partial_state_bytes"] == 512
    assert batched["coalescing_partial_state_bytes"] == 1024
    assert (
        batched["coalesced_output_bytes"]
        == interleaved["coalesced_output_bytes"]
        == 1536
    )
    assert batched["uncoalesced_output_bytes"] == 2560


def test_prefix_matches_independent_scalar_dot_for_extreme_signed_inputs():
    generator = np.random.default_rng(42)
    codes = generator.integers(-128, 128, size=(3, 253), dtype=np.int16).astype(np.int8)
    weights = generator.integers(-128, 128, size=(253, 3), dtype=np.int16).astype(
        np.int8
    )
    expected = [
        [sum(int(a) * int(b) for a, b in zip(row, col)) for col in weights.T]
        for row in codes
    ]
    for lanes in (1, 2):
        for placement in ("front", "back"):
            actual, _ = prefix(codes, weights, lanes=lanes, placement=placement)
            np.testing.assert_array_equal(actual[:, -1, :3], expected)
            assert np.count_nonzero(actual[:, :, 3:]) == 0


def test_high_only_row_cannot_receive_free_coalescing_storage():
    values = np.zeros((1, 128, 128), np.int32)
    with pytest.raises(ValueError):
        stream(
            values,
            values,
            np.array([False]),
            np.array([True]),
            order=(0,),
            schedule="interleaved",
        )
