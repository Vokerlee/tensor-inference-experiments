"""Real in-place address transitions, independent lane bytes and raw exceptions."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quad_accumulator_storage import QuadStore


def test_inplace_raw_compressed_raw_compressed_keeps_neighbors_and_tail():
    store = QuadStore(3)
    random = np.random.default_rng(42)
    neighbors = random.standard_normal((4, 128)).astype(np.float32)
    for index in (0, 2):
        store.store(index, neighbors, [0] * 4)
    other_words = store.words[[0, 2]].copy()
    other_control = store.control[[0, 2]].copy()
    allocation_address = store.words.__array_interface__["data"][0]
    raw = neighbors.copy()
    raw[0, 0] = -0.0
    integers = random.integers(-(1 << 22), 1 << 22, (4, 128), dtype=np.int32)
    compact = np.ldexp(integers.astype(np.float32), -20)
    for values, expected_words in [(raw, 4), (compact, 3), (raw, 4), (compact, 3)]:
        old_tail = store.words[1, 3].copy()
        assert store.store(1, values, [-20] * 4) == expected_words
        if expected_words == 3:
            np.testing.assert_array_equal(store.words[1, 3], old_tail)
            for lane in range(128):
                packed = b"".join(
                    int(integers[row, lane]).to_bytes(3, "little", signed=True)
                    for row in range(4)
                )
                assert store.words[1, :3, lane].astype("<u4").tobytes() == packed
        actual, exponent, read_words = store.load(1)
        assert actual.tobytes() == values.tobytes()
        assert exponent.tolist() == [-20] * 4
        assert read_words == expected_words
        assert store.words.__array_interface__["data"][0] == allocation_address
        np.testing.assert_array_equal(store.words[[0, 2]], other_words)
        np.testing.assert_array_equal(store.control[[0, 2]], other_control)
    assert store.reserved_bytes == 3 * (2048 + 16)


def test_raw_mode_preserves_nan_payloads_signed_zero_and_subnormals():
    words = np.array(
        [0x80000000, 0x7FC00013, 0x7F800013, 0xFF800000, 1, 0x80000001, 0, 0],
        dtype=np.uint32,
    ).reshape(4, 2)
    store = QuadStore(1, lanes=2)
    assert store.store(0, words.view(np.float32), [-149] * 4) == 4
    restored, _, count = store.load(0)
    assert count == 4
    assert restored.view(np.uint32).tobytes() == words.tobytes()


def test_lane_independence_signed_limits_and_individual_vector_exponents():
    integers = np.tile(np.array([-(1 << 23), (1 << 23) - 1], np.int32), (4, 1))
    exponents = np.array([-149, -100, 0, 100], np.int16)
    values = np.ldexp(integers.astype(np.float32), exponents[:, None])
    store = QuadStore(1, lanes=2)
    assert store.store(0, values, exponents) == 3
    # Poison the stale fourth word: it must never contribute to compact reads.
    store.words[0, 3] = 0xDEADBEEF
    actual, exponent, count = store.load(0)
    assert actual.tobytes() == values.tobytes()
    np.testing.assert_array_equal(exponent, exponents)
    assert count == 3


def test_malformed_control_geometry_and_uninitialized_access():
    with pytest.raises(ValueError):
        QuadStore(1 << 30)
    store = QuadStore(1, lanes=2)
    with pytest.raises(ValueError, match="uninitialized"):
        store.load(0)
    store.store(0, np.zeros((4, 2), np.float32), [0] * 4)
    store.control[0, 9] = 1
    with pytest.raises(ValueError, match="reserved"):
        store.load(0)
    store.control[0, 9] = 0
    store.control[0, 0] = 17
    with pytest.raises(ValueError, match="unknown"):
        store.load(0)
    for index in (-1, 1):
        with pytest.raises(ValueError):
            store.load(index)
