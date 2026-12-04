"""Compare cost accounting to emitted packets plus explicitly built edge bytes."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from profile_spatial_source_packets import price_call
from spatial_source_packet import PacketLayout, directory, pack


def test_real_odd_edges_directory_and_k_tail_match_emitted_storage():
    h, w, channels, block = 3, 5, 257, 2
    widths = np.array([[0, 4, 6, 8], [8, 8, 4, 0]], np.uint8)
    layout = PacketLayout(4, channels)
    fine = np.full((4, channels), -7, np.int8)
    exponents = np.full((4, 2), -8, np.int16)
    packets = [pack(layout, fine, exponents, row) for row in widths]
    index = directory([len(packet) for packet in packets])
    index += bytes((-len(index)) % 64)
    edge_rows = h * w - 2 * block**2
    edges = bytearray()
    for length in (256, 1):
        # A separate contiguous group stream: all int16 exponents, then A8 codes.
        strip = bytearray(edge_rows * 2 + edge_rows * length)
        strip += bytes((-len(strip)) % 64)
        edges += strip
    emitted = index + b"".join(packets) + edges
    row = price_call(dict(shape=[h, w, channels, 128]), widths, block)
    assert row["packed_source_bytes"] == len(emitted)
    assert row["edge_stream_bytes"] == len(edges)
    assert row["cached_mode_directory_bytes"] == len(widths) + 4 * (len(widths) + 1)
    assert row["uncached_k_rewalk_bytes"] - len(emitted) == 128 + len(index)


def test_no_complete_tiles_has_only_dense8_edge_stream():
    row = price_call(dict(shape=[1, 3, 257, 96]), np.empty((0, 16), np.uint8), 4)
    assert row["spatial_packets"] == row["mode_header_bytes"] == 0
    assert row["packed_source_bytes"] == row["dense_pot8_bytes"]
    assert row["packed_source_bytes"] == row["uncached_k_rewalk_bytes"]


import json
import hashlib

import pytest
from audit_spatial_source_packets import audit_wire
from spatial_joint_audit import verify as verify_joint
import profile_spatial_source_packets as profiler


@pytest.mark.parametrize(
    "case", ("energy-t4", "energy-t6", "identity-energy-t4", "identity-energy-t6")
)
@pytest.mark.parametrize("penalty", (0, 1536))
def test_joint_wire_modes_budget_and_odd_k_tail_are_replayable(
    tmp_path, monkeypatch, case, penalty
):
    monkeypatch.setattr(profiler, "ROOT", tmp_path)
    source = np.random.default_rng(42).normal(size=(1, 8, 8, 257)).astype(np.float32)
    np.savez_compressed(tmp_path / "source.npz", source=source)
    capture = tmp_path / "report.json"
    capture.write_text(
        json.dumps(
            dict(
                status="complete",
                calls=[
                    dict(
                        source_shape=list(source.shape),
                        arrays="source.npz",
                        arrays_sha256=hashlib.sha256(
                            (tmp_path / "source.npz").read_bytes()
                        ).hexdigest(),
                    )
                ],
            )
        )
    )
    output = tmp_path / "wire"
    output.mkdir()
    witness = profiler.roundtrip(
        capture, output, case=case, energy_allocator="joint", row_penalty_bytes=penalty
    )
    with np.load(tmp_path / witness["arrays"]) as arrays:
        assert audit_wire(arrays)["checked_source_values"] == 4 * 16 * 257
        mapped = {
            "native-" + name.replace("joint_", "joint-", 1): arrays[name]
            for name in arrays.files
            if name.startswith("joint_")
        }
        for name in ("widths", "lower_coefficient_norm", "upper_coefficient_error"):
            mapped["native-" + name] = arrays[name]
        assert verify_joint(witness["joint_call"], mapped, case, 4) == 4
    assert witness["energy_allocator"] == "joint"
    assert witness["row_penalty_bytes"] == penalty
    assert witness["use_haar"] == (not case.startswith("identity"))


def test_wire_witness_policy_mismatches_are_rejected():
    campaign = dict(
        settings=dict(energy_allocator="joint", row_penalty_bytes=1536),
        cases=[dict(case="energy-t6")],
    )
    witness = dict(
        case="energy-t6",
        tolerance_bits=6,
        energy_allocator="joint",
        row_penalty_bytes=1536,
    )
    assert profiler.validate_wire_policy(campaign, witness)["case"] == "energy-t6"
    for key, bad in [
        ("energy_allocator", "admission"),
        ("row_penalty_bytes", 0),
        ("case", "energy-t4"),
        ("use_haar", False),
        ("tolerance_bits", 4),
    ]:
        with pytest.raises(ValueError, match="witness"):
            profiler.validate_wire_policy(campaign, dict(witness, **{key: bad}))


def test_legacy_wire_policy_defaults_still_match_old_reports():
    campaign = dict(settings={}, cases=[dict(case="energy-t4")])
    assert (
        profiler.validate_wire_policy(
            campaign, dict(drop_order="fixed", tolerance_bits=4)
        )["energy_allocator"]
        == "admission"
    )
