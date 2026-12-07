from dataclasses import replace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from packet_service_floor import Contract, demand


def inputs(m=128, k=512, n=128):
    rows = m * ((k + 255) // 256)
    panels = (n + 127) // 128
    packet = dict(
        stream_beats={"256": rows * 2},
        stream_arg_read_beats={"256": rows * 2 * panels},
        row_aligned_beats={"256": rows * 2},
        row_aligned_arg_read_beats={"256": rows * 2 * panels},
        statistics=dict(dense_high_rows=rows // 2, sparse_high_rows=rows - rows // 2),
    )
    work = dict(
        low_vectors=rows * panels,
        high_vectors=(rows // 2) * panels,
        sparse_weight_rows=rows * panels,
        sparse_vector_adds=rows * panels // 2,
        nonzero_integer_center_vectors=rows * panels,
        floating_offset_vectors=0,
    )
    return packet, work


def test_result_materialization_pays_all_raw_low_and_high_reads_and_writes():
    packet, work = inputs()
    c = Contract(1 << 20, 1 << 20, result_beat_bytes=256)
    material = demand((128, 512, 128), packet, work, c, header_window=True)
    fused = demand(
        (128, 512, 128),
        packet,
        work,
        replace(c, result_placement="fused"),
        header_window=True,
    )
    assert material["result_read_beats"] - fused["result_read_beats"] == 512 * 2
    assert material["result_write_beats"] - fused["result_write_beats"] == 512 * 2
    assert fused["result_read_beats"] == 128 * 2
    assert material["service_floor"] >= fused["service_floor"]


def test_weight_stationary_order_trades_source_passes_for_weight_reloads():
    packet, work = inputs(1024, 2880, 1152)
    c = Contract(1 << 20, 1 << 20, loop_order="NKM")
    stationary = demand((1024, 2880, 1152), packet, work, c, header_window=False)
    source = demand(
        (1024, 2880, 1152),
        packet,
        work,
        replace(c, loop_order="MKN"),
        header_window=False,
    )
    assert stationary["loop"]["source_passes"] == 9
    assert stationary["loop"]["weight_reload_count"] == 1
    assert source["loop"]["source_passes"] == 1
    assert source["loop"]["weight_reload_count"] == 8
    larger = demand(
        (1024, 2880, 1152),
        packet,
        work,
        replace(c, result_bytes=4 << 20),
        header_window=False,
    )
    assert larger["loop"]["source_passes"] == 2
    assert larger["loop"]["n_tile_panels"] == 7


def test_more_vector_ports_cannot_raise_the_fixed_policy_floor():
    packet, work = inputs()
    c = Contract(
        1 << 20, 1 << 20, argument_port="1r1w", result_port="1r1w", local_weight_ports=1
    )
    first = demand((128, 512, 128), packet, work, c, header_window=True)
    fast = demand(
        (128, 512, 128),
        packet,
        work,
        replace(c, vector_units=4, local_weight_ports=4),
        header_window=True,
    )
    assert fast["service_floor"] <= first["service_floor"]
    assert first["reserved"]["additional_local_weight_bytes"] > 0


def test_capacity_failure_is_reported_instead_of_granting_free_storage():
    packet, work = inputs()
    result = demand(
        (128, 512, 128), packet, work, Contract(1024, 1024), header_window=True
    )
    assert result["feasible"] is False
    with pytest.raises(ValueError):
        Contract(1024, 1024, argument_port="unlimited")


def test_result_width_is_independent_of_argument_packet_width():
    packet, work = inputs()
    contract = Contract(1 << 20, 1 << 20, beat_bytes=256, result_beat_bytes=256)
    slow = demand((128, 512, 128), packet, work, contract, header_window=True)
    wide = demand(
        (128, 512, 128),
        packet,
        work,
        replace(contract, result_beat_bytes=512),
        header_window=True,
    )
    assert slow["resources"]["result"] == 2 * wide["resources"]["result"]
    assert slow["resources"]["argument"] == wide["resources"]["argument"]
    assert (
        slow["resources"]["array_fp32_return"] == wide["resources"]["array_fp32_return"]
    )
