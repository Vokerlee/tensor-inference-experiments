"""Capacity maximality, memory-edge separation and arithmetic/metadata invariants."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from matmul_residency import ledger, pooled_fast_bytes, state_plan


def test_pooled_capacity_is_maximal_against_enumerated_independent_inventory():
    for budget in range(512, 40000, 127):
        feasible = [
            q
            for q in range(1, 100)
            if 3 * q * 512 + ((q + 15) // 16) * 512 + 16 * q + 4 * q + 8 <= budget
        ]
        if not feasible:
            with pytest.raises(ValueError):
                state_plan("pooled", 400, budget)
        else:
            plan = state_plan("pooled", 400, budget)
            assert plan.row_tile == 4 * max(feasible)
            assert pooled_fast_bytes(plan.row_tile // 4) <= budget
    assert state_plan("raw", 14784, 2 << 20).row_tile == 4096
    assert state_plan("pooled", 14784, 2 << 20).row_tile == 5280


def test_retained_argument_weights_still_reprogram_a_single_array_context():
    common = dict(
        m=14784,
        k=4096,
        n=4096,
        result_bytes=2 << 20,
        argument_bytes=2 << 20,
        staging_rows=128,
        scale_location="argument",
        replacement="min",
    )
    raw, _, _ = ledger(mode="raw", **common)
    small, _, _ = ledger(mode="dedicated", **common)
    assert (
        raw["rhs_backing_to_argument_bytes"]
        == small["rhs_backing_to_argument_bytes"]
        == 16 << 20
    )
    assert raw["rhs_argument_to_array_programming_bytes"] == 64 << 20
    assert small["rhs_argument_to_array_programming_bytes"] == 116 * (16 << 20)
    assert small["result_sram_feedback_raw_bytes"] == 0
    assert (
        small["dedicated_accumulator_feedback_bytes"]
        == raw["result_sram_feedback_raw_bytes"]
    )
    assert small["integer_MACs"] == raw["integer_MACs"]
    assert raw["argument_total_reserved_bytes"] <= 2 << 20


def test_single_group_retains_the_array_context_and_tail_contract_rejects():
    result, refs, trace = ledger(
        m=1000,
        k=256,
        n=128,
        result_bytes=1024,
        argument_bytes=65536,
        mode="raw",
        staging_rows=1,
        scale_location="separate-control",
        replacement="pinned",
    )
    assert result["row_tiles"] == 500
    assert len(refs) == 1 and len(trace) == 1
    assert result["rhs_array_programming_events"] == 1
    with pytest.raises(ValueError):
        ledger(
            m=1,
            k=257,
            n=128,
            result_bytes=4096,
            argument_bytes=65536,
            mode="raw",
            staging_rows=1,
            scale_location="argument",
            replacement="min",
        )
    with pytest.raises(ValueError, match="bounded analysis"):
        ledger(
            m=10**15,
            k=256,
            n=128,
            result_bytes=1024,
            argument_bytes=65536,
            mode="raw",
            staging_rows=1,
            scale_location="argument",
            replacement="min",
        )
