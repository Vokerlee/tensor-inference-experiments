"""Independent bitstream/geometry audit without importing the packet producer.

Reconstruct signed codes directly from wire bits and compare against declared
fine-code remapping. Recount every saved-mode storage ledger independently.
This verifies a representation, not packed full-model inference or hardware.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from spatial_joint_audit import verify as verify_joint


ROOT = Path(__file__).resolve().parents[1]


def load_arrays(path, expected):
    path = path.resolve()
    path.relative_to(ROOT)
    if digest(path) != expected:
        raise ValueError("parent array digest changed")
    return np.load(path, allow_pickle=False)


def audit_wire(arrays):
    fine, exponents, widths = (
        arrays[key] for key in ("fine_codes", "fine_exponents", "widths")
    )
    expected = arrays["expected_coefficients"]
    assert fine.dtype == np.int8 and exponents.dtype == np.int16
    assert widths.dtype == np.uint8 and expected.dtype == np.float32
    assert arrays["packet_arena"].dtype == arrays["packet_directory"].dtype == np.uint8
    tiles, rows, channels = fine.shape
    assert widths.shape == (tiles, rows)
    assert exponents.shape == (tiles, rows, (channels + 255) // 256)
    assert set(np.unique(widths)) <= {0, 4, 6, 8}
    assert np.all(fine >= -127)
    arena = arrays["packet_arena"].tobytes()
    offsets = np.frombuffer(arrays["packet_directory"].tobytes(), "<u4")
    assert len(offsets) == tiles + 1 and offsets[0] == 0 and offsets[-1] == len(arena)
    decoded = np.zeros_like(fine, dtype=np.float32)
    checked = 0
    for tile in range(tiles):
        packet = arena[int(offsets[tile]) : int(offsets[tile + 1])]
        assert len(packet) >= 64 and len(packet) % 64 == 0
        header = int.from_bytes(packet[:64], "little")
        assert header >> (2 * rows) == 0
        modes = [((header >> (2 * row)) & 3) for row in range(rows)]
        assert [(0, 4, 6, 8)[mode] for mode in modes] == widths[tile].tolist()
        active = np.flatnonzero(widths[tile])
        cursor = 64
        for group, start in enumerate(range(0, channels, 256)):
            length = min(256, channels - start)
            begin = cursor
            steps = np.frombuffer(packet[cursor : cursor + 2 * len(active)], "<i2")
            cursor += 2 * len(active)
            for index, row in enumerate(active):
                width = int(widths[tile, row])
                nbytes = (length * width + 7) // 8
                packed = int.from_bytes(packet[cursor : cursor + nbytes], "little")
                assert packed >> (length * width) == 0
                unsigned = np.array(
                    [
                        (packed >> (j * width)) & ((1 << width) - 1)
                        for j in range(length)
                    ],
                    np.int16,
                )
                signed = np.where(
                    unsigned >= 1 << (width - 1), unsigned - (1 << width), unsigned
                )
                oracle = np.clip(
                    np.rint(
                        fine[tile, row, start : start + length].astype(np.float64)
                        / (1 << (8 - width))
                    ),
                    -(1 << (width - 1)),
                    (1 << (width - 1)) - 1,
                )
                np.testing.assert_array_equal(signed, oracle)
                assert int(steps[index]) == int(exponents[tile, row, group]) + 8 - width
                decoded[tile, row, start : start + length] = np.ldexp(
                    signed.astype(np.float32), int(steps[index])
                )
                cursor += nbytes
                checked += length
            padding = (-(cursor - begin)) % 64
            assert not any(packet[cursor : cursor + padding])
            cursor += padding
        assert cursor == len(packet)
    decoded = decoded.reshape(expected.shape)
    np.testing.assert_array_equal(decoded, expected)
    different = decoded.view(np.uint32) != expected.view(np.uint32)
    assert not np.any(different & ((decoded != 0) | (expected != 0)))
    return dict(
        checked_source_values=fine.size,
        checked_retained_codes=checked,
        zero_sign_changes=int(different.sum()),
        packet_arena_bytes=len(arena),
        decoded_identity=array_identity(decoded),
        expected_identity=array_identity(expected),
    )


def rounded64(values):
    return ((values + 63) // 64) * 64


def independent_cost(call, widths, block):
    h, w, channels, _ = call["shape"]
    tiles = (h // block) * (w // block)
    assert widths.shape == (tiles, block**2)
    assert set(np.unique(widths)) <= {0, 4, 6, 8}
    active = np.count_nonzero(widths, axis=1)
    strips = 0
    edges = h * w - tiles * block**2
    dense = {b: 0 for b in (4, 6, 8)}
    edge_bytes = 0
    groups = 0
    for start in range(0, channels, 256):
        length = min(256, channels - start)
        raw = 2 * active + ((widths.astype(np.int64) * length + 7) // 8).sum(1)
        strips += int(rounded64(raw).sum())
        edge_bytes += int(rounded64(edges * (2 + length)))
        for bits in dense:
            dense[bits] += int(rounded64(h * w * (2 + (length * bits + 7) // 8)))
        groups += 1
    header = tiles * 64
    directory = int(rounded64(4 * (tiles + 1))) if tiles else 0
    return dict(
        packed_source_bytes=strips + header + directory + edge_bytes,
        coefficient_strip_bytes=strips,
        mode_header_bytes=header,
        directory_bytes=directory,
        edge_stream_bytes=edge_bytes,
        cached_mode_directory_bytes=(
            (tiles * ((block**2 * 2 + 7) // 8) + 4 * (tiles + 1)) if tiles else 0
        ),
        uncached_k_rewalk_bytes=strips + groups * (header + directory) + edge_bytes,
        dense_pot8_bytes=dense[8],
        dense_pot6_bytes=dense[6],
        dense_pot4_bytes=dense[4],
        spatial_packets=tiles,
        k_strips=tiles * groups,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "spatial_joint_audit.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    report = json.loads(args.evidence.read_text())
    assert report["status"] == "complete"
    witness = report["native_roundtrip"]
    with load_arrays(ROOT / witness["arrays"], witness["arrays_sha256"]) as arrays:
        wire = audit_wire(arrays)
    for key in wire:
        if key in witness:
            assert wire[key] == witness[key], key
    campaign = report["saved_mode_costs"]
    path = ROOT / campaign["parent_report"]
    assert digest(path) == campaign["parent_report_sha256"]
    parent = json.loads(path.read_text())
    settings = parent["settings"]
    assert witness.get("energy_allocator", "admission") == settings.get(
        "energy_allocator", "admission"
    )
    assert witness.get("row_penalty_bytes", 0) == settings.get("row_penalty_bytes", 0)
    assert witness.get("drop_order", "fixed") == settings.get("drop_order", "fixed")
    native_case = witness.get("case", "energy-t4")
    assert witness.get("tolerance_bits", 4) == int(native_case.rsplit("t", 1)[1])
    assert witness.get("use_haar", True) == (not native_case.startswith("identity"))
    checked_joint_packets = 0
    if settings.get("energy_allocator", "admission") == "joint":
        with load_arrays(ROOT / witness["arrays"], witness["arrays_sha256"]) as arrays:
            mapped = {
                "native-" + name.replace("joint_", "joint-", 1): arrays[name]
                for name in arrays.files
                if name.startswith("joint_")
            }
            for saved, name in (
                ("widths", "widths"),
                ("lower_coefficient_norm", "lower_coefficient_norm"),
                ("upper_coefficient_error", "upper_coefficient_error"),
            ):
                mapped["native-" + name] = arrays[saved]
            checked_joint_packets = verify_joint(
                witness["joint_call"], mapped, native_case, 4
            )
    expected_cases = {
        row["case"] for row in parent["cases"] if "energy-t" in row["case"]
    }
    assert native_case in expected_cases
    assert expected_cases == {row["case"] for row in campaign["cases"]}
    checked, cases = 0, []
    for row in campaign["cases"]:
        source = next(case for case in parent["cases"] if case["case"] == row["case"])
        assert source["metrics"] == row["metrics"]
        assert len(row["calls"]) == len(source["calls"])
        sums = dict.fromkeys(row["totals"], 0)
        peak = 0
        with load_arrays(ROOT / source["arrays"], source["arrays_sha256"]) as arrays:
            for actual, call in zip(row["calls"], source["calls"], strict=True):
                assert (actual["layer"], actual["input_index"]) == (
                    call["layer"],
                    call["input_index"],
                )
                costs = independent_cost(
                    call,
                    arrays[call["trace_prefix"] + "-widths"],
                    parent["settings"]["tile_size"],
                )
                assert actual == dict(
                    layer=call["layer"], input_index=call["input_index"], **costs
                )
                for key in sums:
                    sums[key] += costs[key]
                peak = max(peak, costs["cached_mode_directory_bytes"])
                checked += 1
        assert sums == row["totals"] and peak == row["peak_mode_directory_cache_bytes"]
        cases.append(
            dict(case=row["case"], totals=sums, peak_mode_directory_cache_bytes=peak)
        )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            parent_report=str(args.evidence.resolve().relative_to(ROOT)),
            parent_report_sha256=digest(args.evidence),
            wire=wire,
            checked_calls=checked,
            checked_joint_packets=checked_joint_packets,
            cases=cases,
            limitations=[
                "No independent full-model inference, source-statistic rerun, target schedule, hardware cycles or energy"
            ]
        ),
    )
    print(checked, "mode/geometry records audited; wire", wire, flush=True)


if __name__ == "__main__":
    main()
