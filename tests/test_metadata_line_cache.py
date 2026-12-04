"""Independent uncached bytes, forced conflicts, persistence and padded tails."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from metadata_line_cache import RecordCache


def test_random_access_matches_independent_uncompressed_memory():
    rng = np.random.default_rng(20261204)
    cache = RecordCache(73, lines=2)
    reference = [bytes(16) for _ in range(73)]
    for step in range(2000):
        record = int(rng.integers(73))
        if step % 3:
            value = rng.bytes(16)
            cache.write(record, value)
            reference[record] = value
        else:
            assert cache.read(record) == reference[record]
        if step % 107 == 0:
            cache.flush()
    cache.flush()
    assert cache.memory[: 73 * 16] == b"".join(reference)
    assert cache.memory[73 * 16 :] == bytes(len(cache.memory) - 73 * 16)
    assert cache.counts()["cache_data_bytes"] == 1024


def test_resident_line_survives_many_reduction_steps_without_writeback():
    cache = RecordCache(32)
    for group in range(16):
        for record in range(32):
            if group:
                assert cache.read(record) == bytes([group - 1]) * 16
            if group < 15:
                cache.write(record, bytes([group]) * 16)
    before = cache.counts()
    cache.discard_dead()
    assert cache.counts() == before
    assert before["read_transactions"] == 1
    assert before["write_transactions"] == 0


def test_dirty_conflicts_cost_full_line_write_and_read():
    cache = RecordCache(64)
    cache.write(0, b"a" * 16)
    cache.write(32, b"b" * 16)
    assert cache.read(0) == b"a" * 16
    assert cache.transfers == [(1, 0, 0), (2, 1, 0), (2, 0, 1), (3, 1, 1), (3, 0, 0)]
    cache.flush()
    assert cache.memory[32 * 16 : 33 * 16] == b"b" * 16


def test_geometry_and_value_rejections_are_pre_mutation():
    for kwargs in (
        dict(records=0),
        dict(records=1 << 30),
        dict(records=1, lines=0),
        dict(records=1, record_bytes=17),
    ):
        with pytest.raises(ValueError):
            RecordCache(**kwargs)
    cache = RecordCache(1)
    for record in (-1, 1):
        with pytest.raises(ValueError):
            cache.read(record)
    with pytest.raises(ValueError):
        cache.write(0, b"short")
    assert cache.accesses == 0 and not cache.transfers
