"""Check actual reservations, dependencies, lane/port service and alias barriers."""

from pathlib import Path
import json
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_inverse_schedule import Contract, receiver


from spatial_inverse_schedule_audit import audit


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


def test_persisted_trace_checks_and_rejects_resource_overbooking():
    c = Contract(product_latency=3, inverse_lanes=4)
    original = receiver(
        [0xFFFF, 0xFFFF], size=4, edge_rows=0, groups=2, contract=c, trace=True
    )
    restored = json.loads(json.dumps(original))
    assert audit(restored, c)["peak_inverse_issues"] > 1
    with pytest.raises(AssertionError):
        audit(restored, Contract(product_latency=3, inverse_lanes=1))
    restored["packets"][0]["writes"][0] = restored["packets"][0]["read_barrier"] - 1
    with pytest.raises(AssertionError):
        audit(restored, c)


def test_folded_input_contract_removes_half_issues_without_changing_density():
    c = Contract(product_latency=3, inverse_lanes=2)
    arguments = dict(size=4, edge_rows=1, groups=2, contract=c, trace=True)
    original = receiver([0xFFFF, 1, 0x7355], **arguments)
    folded = receiver([0xFFFF, 1, 0x7355], fold_normalization=True, **arguments)
    audit(folded, c, fold_normalization=True)
    assert folded["inverse_halves"] == 0 < original["inverse_halves"]
    assert folded["inverse_adds"] == original["inverse_adds"]
    assert folded["final_result_writes"] == original["final_result_writes"]
    assert folded["schedule_ticks"] < original["schedule_ticks"]
