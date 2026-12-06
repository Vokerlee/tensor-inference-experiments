"""Exhaustive optimality against a separate dynamic-programming oracle."""

from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from operand_replacement import audit_slots, replacement_trace


def optimum(references, capacity):
    @lru_cache(None)
    def suffix(position, contents):
        if position == len(references):
            return 0
        block = references[position]
        if block in contents:
            return suffix(position + 1, contents)
        if not capacity:
            return 1 + suffix(position + 1, ())
        if len(contents) < capacity:
            return 1 + suffix(position + 1, tuple(sorted((*contents, block))))
        return 1 + min(
            suffix(position + 1, tuple(sorted((set(contents) - {old}) | {block})))
            for old in contents
        )

    return suffix(0, ())


def test_min_is_optimal_on_every_seven_reference_three_operand_trace():
    for sequence in product(range(3), repeat=7):
        references = np.array(sequence, dtype=np.int32)
        for capacity in (0, 1, 2, 3):
            trace = replacement_trace(references, capacity, policy="min")
            misses = audit_slots(references, capacity, trace)
            assert misses == optimum(sequence, capacity)


def test_partial_permanent_pinning_is_not_the_optimal_reuse_bound():
    references = np.tile(np.arange(4, dtype=np.int32), 2)
    results = {}
    for policy in ("cold", "lru", "pinned", "min"):
        trace = replacement_trace(
            references, 3, policy=policy, protected=(0, 1) if policy == "pinned" else ()
        )
        results[policy] = audit_slots(
            references, 3, trace, allow_cold_miss=policy == "cold"
        )
    assert results == dict(cold=8, lru=8, pinned=6, min=5)


def test_trace_tampering_and_all_resident_bounds():
    references = np.tile(np.arange(4, dtype=np.int32), 3)
    trace = replacement_trace(references, 4, policy="min")
    assert audit_slots(references, 4, trace) == 4
    trace[0, 1] = 1
    with pytest.raises(ValueError):
        audit_slots(references, 4, trace)
    with pytest.raises(ValueError):
        replacement_trace(references, 3, policy="pinned", protected=(0, 1, 2))


def test_mru_matches_optimal_on_cold_cyclic_scans():
    for distinct in range(1, 13):
        for passes in range(1, 8):
            refs = np.tile(np.arange(distinct, dtype=np.int32), passes)
            for slots in range(1, distinct + 1):
                mru = audit_slots(
                    refs, slots, replacement_trace(refs, slots, policy="mru")
                )
                best = audit_slots(
                    refs, slots, replacement_trace(refs, slots, policy="min")
                )
                assert mru == best


def test_mru_is_history_based_and_not_optimal_for_arbitrary_traces():
    prefix = [0, 1, 0, 2, 0]
    left = np.array(prefix + [1, 2, 1], np.int32)
    right = np.array(prefix + [0, 0, 0], np.int32)
    np.testing.assert_array_equal(
        replacement_trace(left, 2, policy="mru")[: len(prefix)],
        replacement_trace(right, 2, policy="mru")[: len(prefix)],
    )
    refs = np.array([0, 1, 2, 1], np.int32)
    assert audit_slots(refs, 2, replacement_trace(refs, 2, policy="mru")) == 4
    assert optimum(tuple(refs), 2) == 3
