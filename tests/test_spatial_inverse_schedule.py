"""Check actual reservations, dependencies, lane/port service and alias barriers."""

from collections import Counter
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_inverse_program import compile_inverse, InverseProgram
from spatial_inverse_schedule import Contract, receiver


def audit(result, contract, *, inverse=True):
    issue_end = 0
    output_end = 0
    slots = [0] * contract.buffers
    lanes = Counter()
    for row in result["packets"]:
        assert row["issue_begin"] >= issue_end
        assert row["arrival"] >= slots[row["slot"]]
        assert (
            row["arrival"]
            == row["issue_begin"] + contract.product_latency + contract.partial_latency
        )
        size, mask = row["size"], row["mask"]
        program = (
            compile_inverse(size, mask)
            if inverse and size > 1
            else InverseProgram(
                size,
                mask,
                (),
                tuple(i + 1 if mask & (1 << i) else 0 for i in range(size**2)),
            )
        )
        ready = {0: 0, **row["releases"]}
        for identity, start, end in row["operations"]:
            op = program.operations[identity - size**2 - 1]
            assert start >= max(ready[abs(op.left)], ready[abs(op.right)])
            assert end == start + contract.inverse_latency
            lanes[start] += 1
            ready[identity] = end
        for signal, start in zip(program.outputs, row["writes"], strict=True):
            assert start >= ready[abs(signal)] + 1
            assert start >= row["read_barrier"]  # In-place state expansion is safe.
            assert start >= output_end
            output_end = start + 1
        issue_end = row["issue_end"]
        slots[row["slot"]] = row["end"]
    assert max(lanes.values(), default=0) <= contract.inverse_lanes
    assert result["schedule_ticks"] == output_end


@pytest.mark.parametrize("lanes", [1, 2, 4, 8])
@pytest.mark.parametrize("buffers", [1, 2])
def test_real_reservations_and_output_traffic(lanes, buffers):
    c = Contract(product_latency=7, inverse_lanes=lanes, buffers=buffers)
    masks = [0xFFFF, 1, 0x7777, 0x9B01, 1, 0xFFFF]
    result = receiver(masks, size=4, edge_rows=7, groups=3, contract=c, trace=True)
    audit(result, c)
    assert result["weight_programming_events"] == 3
    assert result["final_result_writes"] == 6 * 16 + 7
    assert result["nonterminal_result_reads"] == 2 * result["retained_rows"]
    assert result["dense_index_partial_state_vectors"] == result["rows"]


def test_extra_buffers_remove_single_slot_serialization_without_free_ports():
    masks = [1] * 20
    a = receiver(
        masks, size=4, edge_rows=0, groups=2, contract=Contract(buffers=1), trace=True
    )
    b = receiver(
        masks, size=4, edge_rows=0, groups=2, contract=Contract(buffers=2), trace=True
    )
    assert b["schedule_ticks"] < a["schedule_ticks"]
    assert b["final_result_writes"] == a["final_result_writes"] == 320
    assert (
        b["inverse_register_upper_bound_vectors"]
        == 2 * a["inverse_register_upper_bound_vectors"]
    )


def test_direct_scatter_and_single_group_tail():
    c = Contract(product_latency=0, inverse_lanes=1)
    r = receiver(
        [0b0101], size=2, edge_rows=3, groups=1, contract=c, inverse=False, trace=True
    )
    audit(r, c, inverse=False)
    assert r["inverse_adds"] == r["inverse_halves"] == 0
    assert r["matrix_issues"] == 5 and r["final_result_writes"] == 7
    assert r["nonterminal_result_reads"] == 0


def test_pipelined_inverse_latency_and_setup_are_explicit():
    c = Contract(product_latency=3, inverse_latency=4, inverse_lanes=4, weight_setup=9)
    result = receiver(
        [0xFFFF, 0x1199], size=4, edge_rows=1, groups=2, contract=c, trace=True
    )
    audit(result, c)
    assert result["packets"][0]["issue_begin"] >= 2 * c.weight_setup
