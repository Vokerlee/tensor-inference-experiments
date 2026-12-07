from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from binary_high_state import DENSE, DELTA, ZERO, execute, prepare


def test_dense_seed_reuses_small_changes_without_a_second_seed():
    high = np.zeros((4, 256), np.uint8)
    high[0, :30] = 1
    high[1] = high[0]
    high[1, 200] = 1
    high[3] = high[1]
    schedule = prepare(high)
    np.testing.assert_array_equal(schedule.routes, [DENSE, DELTA, ZERO, DELTA])
    assert schedule.statistics["baseline_dense_vectors"] == 3
    assert schedule.statistics["dense_vectors"] == 1
    assert schedule.statistics["delta_steps"] == 1
    weights = np.arange(256, dtype=np.int16).astype(np.int8)[:, None]
    np.testing.assert_array_equal(
        execute(schedule, weights), high.astype(np.int64) @ weights.astype(np.int64)
    )


def test_int16_boundary_and_every_partial_binary_mask_are_exact():
    high = np.ones((4, 256), np.uint8)
    high[1, :4] = 0
    high[2, :2] = 0
    weights = np.full((256, 128), -128, np.int8)
    output = execute(prepare(high), weights)
    assert output[0, 0] == -32768
    np.testing.assert_array_equal(
        output, high.astype(np.int64) @ weights.astype(np.int64)
    )


def test_random_binary_stream_matches_dense_integer_products():
    rng = np.random.default_rng(501)
    for _ in range(12):
        high = rng.integers(0, 2, (32, 256), dtype=np.uint8)
        for row in range(1, len(high), 2):
            high[row] = high[row - 1]
            indices = rng.choice(256, 3, replace=False)
            high[row, indices] ^= 1
        schedule = prepare(high)
        assert (
            schedule.statistics["dense_vectors"]
            <= schedule.statistics["baseline_dense_vectors"]
        )
        weights = rng.integers(-128, 128, (256, 128), dtype=np.int16).astype(np.int8)
        np.testing.assert_array_equal(
            execute(schedule, weights), high.astype(np.int64) @ weights.astype(np.int64)
        )


def test_nonbinary_or_misaligned_inputs_rejected():
    with pytest.raises(ValueError):
        prepare(np.full((4, 256), 2, np.uint8))
    with pytest.raises(ValueError):
        prepare(np.zeros((4, 255), np.uint8))


def test_backend_limits_change_execution_without_changing_high_products():
    rng = np.random.default_rng(16)
    high = rng.integers(0, 2, (32, 256), dtype=np.uint8)
    high[::4] = 0
    high[::4, :2] = 1
    high[1::4] = high[::4]
    weights = rng.integers(-128, 128, (256, 8), dtype=np.int16).astype(np.int8)
    for limit in (0, 1, 2, 4):
        schedule = prepare(high, degree_limit=limit)
        assert all(len(terms) <= limit for terms in schedule.updates)
        np.testing.assert_array_equal(execute(schedule, weights), high.astype(np.int64) @ weights.astype(np.int64))
    assert prepare(high, degree_limit=0).statistics["direct_sparse_steps"] == 0
    with pytest.raises(ValueError, match="limit"):
        prepare(high, degree_limit=True)


def test_tail_complement_recovers_raw_product_and_pays_new_offset():
    high = np.ones((4, 256), np.uint8)
    high[0, 0] = 0
    high[1, :2] = 0
    high[2, :3] = 0
    weights = np.full((256, 128), -128, np.int8)
    for live in (False, True):
        schedule = prepare(high, tail_complement=True, live=live)
        assert schedule.complements.all()
        assert not np.any(schedule.routes == DENSE)
        effective = execute(schedule, weights)
        rebuilt = effective.astype(np.int64) + schedule.complements[
            :, None
        ] * weights.sum(axis=0, dtype=np.int64)
        np.testing.assert_array_equal(
            rebuilt, high.astype(np.int64) @ weights.astype(np.int64)
        )


def test_complemented_and_raw_state_transitions_preserve_exact_dot():
    rng = np.random.default_rng(433)
    high = rng.integers(0, 2, (32, 256), dtype=np.uint8)
    high[::3] = 1
    high[::3, :2] = 0
    for live in (False, True):
        schedule = prepare(high, tail_complement=True, live=live)
        weights = rng.integers(-128, 128, (256, 128), dtype=np.int16).astype(np.int8)
        actual = execute(schedule, weights).astype(np.int64)
        actual += schedule.complements[:, None] * weights.sum(axis=0, dtype=np.int64)
        np.testing.assert_array_equal(
            actual, high.astype(np.int64) @ weights.astype(np.int64)
        )


def test_opposite_polarity_rejects_delta_before_scanning_source_bits():
    high = np.zeros((3, 256), np.uint8)
    high[0, :3] = 1
    high[1:] = 1
    high[1:, :3] = 0
    high[2, 3] = 0
    schedule = prepare(high, tail_complement=True, live=True)
    assert schedule.statistics["source_polarity_reject_rows"] == 1
    assert schedule.statistics["source_signed_transition_tests"] == 0
    assert schedule.statistics["source_xor_bits"] == 256
    weights = np.full((256, 128), -128, np.int8)
    actual = execute(schedule, weights).astype(np.int64)
    actual += schedule.complements[:, None] * weights.sum(axis=0, dtype=np.int64)
    np.testing.assert_array_equal(
        actual, high.astype(np.int64) @ weights.astype(np.int64)
    )
