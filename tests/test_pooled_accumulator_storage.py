"""All-raw fallback, free/reuse, exact raw payloads and physical split words."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pooled_accumulator_storage import PooledQuadStore


def test_all_raw_fits_bounded_tiers_and_only_fourth_word_uses_exception():
    store = PooledQuadStore(5, fast_slots=1, lanes=2)
    original = []
    for index in range(5):
        bits = np.array(
            [0x80000000, 0x7FC00013 + index, 1, 0, 0xFF800000, 3, 7, index],
            dtype=np.uint32,
        ).reshape(4, 2)
        values = bits.view(np.float32)
        original.append(values)
        assert store.store(index, values, [0] * 4) == 4
        assert store.last_access == dict(
            fast_words=4 if index == 0 else 3, secondary_words=int(index != 0)
        )
        np.testing.assert_array_equal(store.base[index], bits[:3])
    assert store.inventory()["live_fast_exceptions"] == 1
    assert store.inventory()["live_secondary_exceptions"] == 4
    for index, values in enumerate(original):
        actual, ell, count = store.load(index)
        assert actual.tobytes() == values.tobytes()
        assert ell.tolist() == [0] * 4 and count == 4
    total_data = store.base.nbytes + store.fast.nbytes + store.secondary.nbytes
    assert total_data == store.inventory()["uncompressed_data_bytes"]


def test_freed_fast_slot_reused_without_promoting_existing_secondary():
    store = PooledQuadStore(3, fast_slots=1, lanes=2)
    raw = np.full((4, 2), 0.1, dtype=np.float32)
    compact = np.full((4, 2), 4, dtype=np.float32)
    assert store.store(0, raw, [0] * 4) == 4
    assert store.store(1, raw, [0] * 4) == 4
    neighbor = store.base[1].copy()
    assert store.store(0, compact, [0] * 4) == 3
    assert store.store(1, raw, [0] * 4) == 4
    assert store.last_access["secondary_words"] == 1
    assert store.store(2, raw, [0] * 4) == 4
    assert store.last_access == dict(fast_words=4, secondary_words=0)
    np.testing.assert_array_equal(store.base[1], neighbor)
    assert store.inventory()["allocations"] == 3
    assert store.inventory()["frees"] == 1


def test_random_repeated_mode_changes_preserve_every_other_slab():
    rng = np.random.default_rng(20261204)
    store = PooledQuadStore(7, fast_slots=2, lanes=8)
    expected = {}
    for step in range(300):
        index = int(rng.integers(7))
        if step % 2:
            values = rng.integers(-30000, 30000, (4, 8)).astype(np.float32)
        else:
            values = rng.integers(0, 1 << 32, (4, 8), dtype=np.uint32).view(np.float32)
        store.store(index, values, [0] * 4)
        expected[index] = values.copy()
        for key, reference in expected.items():
            assert store.load(key)[0].tobytes() == reference.tobytes()
    info = store.inventory()
    assert info["allocations"] - info["frees"] == (
        info["live_fast_exceptions"] + info["live_secondary_exceptions"]
    )


def test_invalid_geometry_and_uninitialized_load():
    for blocks, fast in [(0, 0), (1, 2), (1 << 30, 0)]:
        with pytest.raises(ValueError):
            PooledQuadStore(blocks, fast_slots=fast)
    store = PooledQuadStore(1, fast_slots=0)
    with pytest.raises(ValueError, match="uninitialized"):
        store.load(0)
