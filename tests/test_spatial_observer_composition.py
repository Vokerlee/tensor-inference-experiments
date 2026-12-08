from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_observer_composition import compose, summarize


def sample():
    return dict(
        layer="stages.0.blocks.0.mlp.fc2",
        input_index=0,
        shape=[5, 5, 257, 129],
        retained_rows=21,
        source_transform_adds=40 * 257,
        integer_square_values=16 * 512 * 3,
    )


def test_literal_reader_pays_whole_words_and_padded_slots():
    widths = np.array([[8, 0, 4, 6] * 4], np.uint8)
    row = compose(sample(), widths, "energy-t4")
    assert row["fine_writes_bytes"] == 16 * 257
    assert row["fine_emit_reads_bytes"] == 12 * 257
    assert row["observer_word_read_bytes"] == 16 * 384
    assert row["literal_fine_edge_bytes"] == 16 * 257 + 12 * 257 + 16 * 384
    assert row["inline_packet_fine_bytes"] == 4112
    assert row["literal_packet_fine_slot_bytes"] == 8192
    assert row["metadata_once_bytes"] == 128
    for bits in ("5", "6", "7", "8"):
        assert row["fixed_controls"][bits]["direct_edge_bytes"] > 0


def test_omitted_rows_are_still_observed_before_their_selection():
    call = dict(
        sample(), shape=[4, 4, 256, 128], retained_rows=0, source_transform_adds=0
    )
    row = compose(
        call, np.zeros((1, 16), np.uint8), "identity-energy-t4", observer_lanes=32
    )
    assert row["fine_emit_reads_bytes"] == 0
    assert row["observer_word_read_bytes"] == 4096
    assert row["literal_fine_edge_bytes"] == 8192
    summary = summarize([row, row])
    assert summary["totals"]["literal_fine_edge_bytes"] == 16384


def test_real_edges_have_no_interior_fine_observer_charge():
    call = dict(
        sample(), shape=[3, 3, 257, 129], retained_rows=9, source_transform_adds=0
    )
    row = compose(call, np.zeros((0, 16), np.uint8), "energy-t4")
    assert row["inline_fine_edge_bytes"] == row["literal_fine_edge_bytes"] == 0
    assert row["literal_packet_fine_slot_bytes"] == 0
    assert (
        summarize([row])["controls"]["8"]["inline_subset_byte_energy_break_even"]
        is None
    )


@pytest.mark.parametrize("lanes", [0, 3, 256, True])
def test_unsupported_read_service_rejects(lanes):
    with pytest.raises(ValueError):
        compose(
            sample(), np.full((1, 16), 8, np.uint8), "energy-t4", observer_lanes=lanes
        )
