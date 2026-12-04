"""Literal byte ledger rejects per-N fine staging and wrong policy metadata."""

import copy
import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_spatial_source_obligations as auditor


def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(auditor, "ROOT", tmp_path)
    width = np.array([[8, 0] * 8], np.uint8)
    path = tmp_path / "arrays.npz"
    np.savez_compressed(path, **{"s-widths": width})
    call = dict(layer="fc2", input_index=0, shape=[4, 4, 256, 129], trace_prefix="s")
    parent = dict(
        settings=dict(row_penalty_bytes=0),
        cases=[
            dict(
                case="energy-t4",
                inputs_complete=1,
                metrics={},
                arrays="arrays.npz",
                arrays_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                calls=[call],
            )
        ],
    )
    # Header64 + strip2112 + directory64; strip is eight A8 rows plus16 exponent bytes, rounded64.
    fields = dict(
        fine_stage_writes_bytes=4096,
        fine_stage_reads_bytes=2048,
        fine_stage_traffic_bytes=6144,
        bitstream_write_bytes=2240,
        bitstream_cached_reads_bytes=4352,
        bitstream_cached_traffic_bytes=6592,
    )
    controls = {
        "5": dict(
            encoded_write_bytes=2624,
            encoded_read_bytes=5248,
            encoded_edge_saving_bytes=1280,
        ),
        "6": dict(
            encoded_write_bytes=3136,
            encoded_read_bytes=6272,
            encoded_edge_saving_bytes=2816,
        ),
    }
    saved = dict(
        layer="fc2",
        input_index=0,
        shape=call["shape"],
        N_panels=2,
        fixed_controls=copy.deepcopy(controls),
        **fields
    )
    for value in controls.values():
        value["fine_to_argument_byte_energy_break_even"] = (
            value["encoded_edge_saving_bytes"] / 6144
        )
    row = dict(
        case="energy-t4",
        row_penalty_bytes=0,
        inputs=1,
        inherited_metrics={},
        calls=[saved],
        totals=fields,
        fixed_controls=controls,
    )
    return row, parent


def test_literal_buffered_encoder_and_two_panel_traffic_pass(tmp_path, monkeypatch):
    row, parent = fixture(tmp_path, monkeypatch)
    assert auditor.check_case(row, parent) == 1


@pytest.mark.parametrize("corruption", ("fine-per-panel", "argument-once", "policy"))
def test_distinct_source_edge_and_policy_corruptions_reject(
    tmp_path, monkeypatch, corruption
):
    row, parent = fixture(tmp_path, monkeypatch)
    if corruption == "fine-per-panel":
        row["calls"][0]["fine_stage_reads_bytes"] *= 2
    elif corruption == "argument-once":
        row["calls"][0]["bitstream_cached_reads_bytes"] = 2240
    else:
        row["row_penalty_bytes"] = 1536
    with pytest.raises(AssertionError):
        auditor.check_case(row, parent)
