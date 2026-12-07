from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from partial_capacity_ledger import scenario


def test_full_shape_exposes_result_capacity_without_ignoring_the_queue():
    raw = scenario(
        256, 4096, 16384, state_bytes=4, header_bytes=0, queue_rows=0, row_alignment=1
    )
    half = scenario(
        256, 4096, 16384, state_bytes=2, header_bytes=2, queue_rows=0, row_alignment=1
    )
    assert raw["native_fp32_output_bytes"] == 4 * 1024**2
    assert (raw["maximum_m_rows"], half["maximum_m_rows"]) == (128, 256)
    assert half["result_reservation_bytes"] == 2 * 1024**2
    assert half["arg_reservation_bytes"] == 1390656
    queued = scenario(
        256, 4096, 16384, state_bytes=2, header_bytes=2, queue_rows=128, row_alignment=1
    )
    assert queued["maximum_m_rows"] == 247 and queued["m_tiles"] == 2
    assert queued["arg_reservation_bytes"] < 2 * 1024**2
    assert queued["result_reservation_bytes"] < 2 * 1024**2


def test_row_alignment_changes_named_schedule_not_the_native_hardware():
    raw = scenario(
        256,
        4096,
        16384,
        state_bytes=4,
        header_bytes=0,
        queue_rows=128,
        row_alignment=64,
    )
    half = scenario(
        256,
        4096,
        16384,
        state_bytes=2,
        header_bytes=2,
        queue_rows=128,
        row_alignment=64,
    )
    assert (raw["maximum_m_rows"], half["maximum_m_rows"]) == (64, 192)
    assert (
        raw["named_schedule_weight_context_promotion_bytes"]
        == 2 * half["named_schedule_weight_context_promotion_bytes"]
    )
    assert raw["prepared_full_weight_bytes"] > raw["general_onchip_budget_bytes"]


def test_excess_queue_yields_no_feasible_rows_not_negative_capacity():
    failed = scenario(
        256, 4096, 4096, state_bytes=2, header_bytes=0, queue_rows=4096, row_alignment=1
    )
    assert failed["maximum_m_rows"] == 0 and failed["m_tiles"] is None
