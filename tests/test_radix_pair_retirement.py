from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from radix_pair_retirement import RadixPairRetirement


def test_masks_order_zero_and_constant_extra_state():
    receiver = RadixPairRetirement(3)
    assert receiver.retained_partial_bytes == 12
    np.testing.assert_array_equal(
        receiver.start(0).view(np.uint32), np.zeros(3, np.uint32)
    )
    for mask in (1, 2, 3, 1, 0, 3):
        low = np.array([4, -256, -0.0], np.float32)
        high = np.array([7, 1, -0.0], np.float32)
        result = receiver.start(mask)
        if mask & 1:
            result = receiver.push(0, low.copy())
        if mask & 2:
            result = receiver.push(1, high.copy())
        exact = (low.astype(np.int64) if mask & 1 else 0) + 256 * (
            high.astype(np.int64) if mask & 2 else 0
        )
        expected = np.broadcast_to(np.float32(exact), (3,)).copy()
        np.testing.assert_array_equal(result.view(np.uint32), expected.view(np.uint32))
        assert receiver.pending == 0 and receiver.retained_partial_bytes == 12


def test_merge_matches_once_rounded_integer_with_cancellation_and_halfway_cases():
    receiver = RadixPairRetirement(128)
    lows = np.arange(-8192, 8192, dtype=np.int64)
    for high in (-(2**22), -65536, -16384, -1, 0, 1, 16384, 65536, 2**22):
        for start in range(0, len(lows), 128):
            low = lows[start : start + 128]
            receiver.start(3)
            assert receiver.push(0, low.astype(np.float32)) is None
            actual = receiver.push(1, np.full(128, high, np.float32))
            expected = (low + 256 * high).astype(np.float32)
            np.testing.assert_array_equal(
                actual.view(np.uint32), expected.view(np.uint32)
            )


def test_random_actual_int8_dots_with_one_wide_source():
    rng = np.random.default_rng(42)
    for k in (1, 7, 128, 256):
        source = rng.integers(-32639, 32640, (5, k), dtype=np.int32)
        weights = rng.integers(-128, 128, (k, 128), dtype=np.int32)
        high = (source + 128) // 256
        low = source - 256 * high
        low_dot = low.astype(np.float32) @ weights.astype(np.float32)
        high_dot = high.astype(np.float32) @ weights.astype(np.float32)
        receiver = RadixPairRetirement()
        for row in range(5):
            receiver.start(3)
            receiver.push(0, low_dot[row].copy())
            actual = receiver.push(1, high_dot[row].copy())
            expected = (source[row].astype(np.int64) @ weights.astype(np.int64)).astype(
                np.float32
            )
            np.testing.assert_array_equal(
                actual.view(np.uint32), expected.view(np.uint32)
            )


def test_rejects_bad_order_fractional_overflow_and_aliases():
    receiver = RadixPairRetirement(2)
    with pytest.raises(ValueError):
        receiver.push(0, np.zeros(2, np.float32))
    receiver.start(3)
    with pytest.raises(ValueError):
        receiver.start(1)
    with pytest.raises(ValueError):
        receiver.push(1, np.zeros(2, np.float32))
    for values in (
        np.array([0.5, 0], np.float32),
        np.array([2**22 + 1, 0], np.float32),
        np.array([np.nan, 0], np.float32),
        np.zeros(2, np.float64),
    ):
        with pytest.raises(ValueError):
            receiver.push(0, values)
    with pytest.raises(ValueError):
        receiver.push(0, receiver.low)
