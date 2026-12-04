"""Set-based audit rejects omitted tier traffic and changed physical words."""

from pathlib import Path
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pooled_accumulator_audit import audit
from pooled_accumulator_storage import PooledQuadStore
from quad_accumulator_storage import QuadStore


def fixture():
    groups, blocks = 4, 3
    store = PooledQuadStore(blocks, fast_slots=1)
    reference = QuadStore(blocks)
    words = np.empty((groups, blocks), np.uint8)
    locations = np.empty((groups, blocks), np.int32)
    reads = np.zeros((groups, blocks, 2), np.uint8)
    writes = np.zeros_like(reads)
    history = []
    for group in range(groups):
        for block in range(blocks):
            if group:
                store.load(block)
                reads[group, block] = list(store.last_access.values())
            value = 0.1 if (group + block) % 3 else 4
            data = np.full((4, 128), value, np.float32)
            words[group, block] = store.store(block, data, [0] * 4)
            writes[group, block] = list(store.last_access.values())
            reference.store(block, data, [0] * 4)
            slot = struct.unpack_from("<I", store.control[block].tobytes(), 9)[0]
            locations[group, block] = -1 if slot == (1 << 32) - 1 else slot
        info = store.inventory()
        history.append(
            [
                info[x]
                for x in (
                    "allocations",
                    "frees",
                    "live_fast_exceptions",
                    "live_secondary_exceptions",
                )
            ]
        )
    arrays = dict(
        locations=locations,
        reads=reads,
        writes=writes,
        pool_history=np.array(history, dtype=np.int32),
        base_words=store.base,
        control=store.control,
        fast_pool=store.fast,
        secondary_pool=store.secondary,
        free_fast=np.array(sorted(store.free_fast), np.int32),
        free_secondary=np.array(sorted(store.free_secondary), np.int32),
    )
    return words, np.zeros((groups, 4, blocks), np.int16), reference, arrays


def test_independent_allocator_and_physical_split_match_reference():
    words, exponents, reference, arrays = fixture()
    result = audit(words, exponents, reference.words, reference.control, arrays, 1)
    assert result["audited_prefix_slabs"] == 12
    assert result["feedback_secondary_words"] > 0


@pytest.mark.parametrize("field", ["reads", "locations", "base_words", "pool_history"])
def test_rehashed_trace_or_physical_tampering_is_rejected(field):
    words, exponents, reference, arrays = fixture()
    arrays[field].flat[0] ^= 1
    with pytest.raises(ValueError):
        audit(words, exponents, reference.words, reference.control, arrays, 1)
