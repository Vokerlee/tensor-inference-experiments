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


def test_inline_headers_erase_the_full_m256_zero_queue_fit():
    controls = {}
    for size in (0, 2, 4):
        for placement in ("arg", "result"):
            controls[size, placement] = scenario(
                256,
                4096,
                16384,
                state_bytes=2,
                header_bytes=size,
                queue_rows=0,
                row_alignment=1,
                header_memory=placement,
            )
    assert controls[0, "result"]["maximum_m_rows"] == 256
    assert controls[2, "result"]["maximum_m_rows"] == 254
    assert controls[4, "result"]["maximum_m_rows"] == 252
    assert controls[2, "result"]["m_tiles"] == controls[4, "result"]["m_tiles"] == 2
    assert controls[4, "arg"]["maximum_m_rows"] == 256
    assert controls[4, "arg"]["requires_result_to_arg_header_path"]
    assert not controls[4, "result"]["requires_result_to_arg_header_path"]
    assert controls[4, "arg"]["arg_reservation_bytes"] == 1407040


def test_placement_grid_fits_declared_arenas_with_charged_queues():
    for width in (0, 2, 4):
        for place in ("arg", "result"):
            for queue in (0, 128):
                for alignment in (1, 64):
                    r = scenario(
                        256,
                        4096,
                        4096,
                        state_bytes=2,
                        header_bytes=width,
                        queue_rows=queue,
                        row_alignment=alignment,
                        header_memory=place,
                    )
                    assert r["arg_reservation_bytes"] <= r["arg_budget_bytes"]
                    assert r["result_reservation_bytes"] <= r["result_budget_bytes"]
                    if width and place == "result" and alignment == 64:
                        assert r["maximum_m_rows"] == 192


def test_early_bound_metadata_is_paid_beyond_existing_descriptors():
    p = scenario(
        256,
        4096,
        16384,
        state_bytes=2,
        header_bytes=4,
        queue_rows=0,
        row_alignment=1,
        header_memory="arg",
        weight_bound_bytes=8,
    )
    assert p["arg_reservation_bytes"] == 1407296
    assert p["weight_bound_metadata_bytes_per_context"] == 8
    assert p["maximum_m_rows"] == 256
    assert p["named_schedule_weight_context_promotion_bytes"] == 64 * 32 * 33608
