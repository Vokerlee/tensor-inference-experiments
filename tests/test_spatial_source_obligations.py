"""Fine staging, true tails and N-panel charging against explicit row counts."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from profile_spatial_source_obligations import obligations
from spatial_source_packet import PacketLayout, directory, pack


def test_fine_codes_write_all_rows_but_read_only_retained_true_tail_values():
    widths = np.array([[8, 0, 4, 6] * 4], np.uint8)
    k = 257
    call = dict(
        shape=[5, 5, k, 129],
        retained_rows=21,
        integer_square_values=16 * 512 * 3,
        source_transform_adds=40 * k,
    )
    row = obligations(call, widths, "energy-t4")
    assert row["fine_stage_writes_bytes"] == 16 * k
    assert row["fine_stage_reads_bytes"] == 12 * k
    assert row["source_transform_scalar_halves"] == 20 * k
    layout = PacketLayout(16, k)
    packet = pack(
        layout, np.full((16, k), 7, np.int8), np.zeros((16, 2), np.int16), widths[0]
    )
    index = directory([len(packet)])
    edges = sum(((9 * (2 + length) + 63) // 64) * 64 for length in (256, 1))
    assert row["bitstream_write_bytes"] == len(packet) + 64 + edges
    assert len(index) == 8
    one_panel = obligations(dict(call, shape=[5, 5, k, 128]), widths, "energy-t4")
    assert one_panel["fine_stage_traffic_bytes"] == row["fine_stage_traffic_bytes"]
    assert (
        row["bitstream_cached_reads_bytes"] - one_panel["bitstream_cached_reads_bytes"]
        == len(packet) - 64 + edges
    )


def test_all_zero_identity_has_no_emission_fine_read_or_haar_work():
    call = dict(
        shape=[4, 4, 256, 128],
        retained_rows=0,
        integer_square_values=16 * 256 * 3,
        source_transform_adds=0,
    )
    row = obligations(call, np.zeros((1, 16), np.uint8), "identity-energy-t4")
    assert row["fine_stage_reads_bytes"] == 0
    assert row["fine_stage_writes_bytes"] == 4096
    assert row["source_transform_scalar_halves"] == 0
    assert row["declared_phase_bytes"]["transform"] == 0


def test_three_statistic_field_bounds_cover_every_symmetric_fine_code():
    codes = np.arange(-127, 128)
    fields = [codes**2]
    for b in (4, 6):
        step = 1 << (8 - b)
        coarse = np.clip(np.rint(codes / step), -(1 << (b - 1)), (1 << (b - 1)) - 1)
        fields.append((codes - step * coarse) ** 2)
    assert [int(256 * f.max()).bit_length() for f in fields] == [22, 16, 12]
