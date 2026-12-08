from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_spatial_observer_composition import check_record, check_totals, reconstruct
from spatial_observer_composition import compose, summarize


def fixture():
    call = dict(
        layer="stages.0.blocks.0.mlp.fc2",
        input_index=0,
        shape=[5, 5, 257, 129],
        retained_rows=21,
        source_transform_adds=40 * 257,
        integer_square_values=16 * 512 * 3,
    )
    widths = np.array([[8, 0, 4, 6] * 4], np.uint8)
    return call, widths


@pytest.mark.parametrize("lanes", [16, 32, 64, 128])
def test_independent_byte_and_slot_checks_on_real_edges(lanes):
    call, widths = fixture()
    row = compose(call, widths, "energy-t4", observer_lanes=lanes)
    check_record(row, reconstruct(call, widths, "energy-t4", lanes))
    check_totals(dict(records=[row, row], **summarize([row, row])))


@pytest.mark.parametrize(
    "field",
    [
        "observer_word_read_bytes",
        "literal_fine_edge_bytes",
        "literal_packet_fine_slot_bytes",
        "encoded_cached_read_bytes",
        "metadata_once_bytes",
    ],
)
def test_missing_observer_or_padding_or_panel_cost_rejects(field):
    call, widths = fixture()
    expected = reconstruct(call, widths, "energy-t4", 128)
    broken = deepcopy(expected)
    broken[field] -= 1
    with pytest.raises(AssertionError):
        check_record(broken, expected)


def test_case_aggregate_and_fixed_reference_damage_rejects():
    call, widths = fixture()
    row = compose(call, widths, "energy-t4")
    case = dict(records=[row], **summarize([row]))
    broken = deepcopy(case)
    broken["totals"]["literal_fine_edge_bytes"] -= 1
    with pytest.raises(AssertionError):
        check_totals(broken)
    broken = deepcopy(case)
    broken["controls"]["7"]["direct_edge_bytes"] -= 1
    with pytest.raises(AssertionError):
        check_totals(broken)
