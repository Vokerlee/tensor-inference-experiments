"""Encode a native receiver and price saved full-model spatial modes.

Actual packet bytes are checked on one existing native source. Full-model
costs use all saved modes and geometry, without claiming their unseen source
values were re-encoded. This is format/access accounting, not target energy.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest
from bounded_row_order import METHODS
from experiment_evidence import save_report, source_provenance
from shared_zero_cohorts import quantize
from spatial_energy_budget import select_energy_budget
from spatial_precision import haar, split_tiles
from spatial_source_packet import PacketLayout, align64, directory, pack, read_group


ROOT = Path(__file__).resolve().parents[1]


def open_arrays(path, expected):
    path = path.resolve()
    path.relative_to(ROOT)
    if digest(path) != expected:
        raise ValueError("parent array digest changed")
    return np.load(path, allow_pickle=False)


def roundtrip(
    capture,
    output,
    *,
    drop_order="fixed",
    case="energy-t4",
    energy_allocator="admission",
    row_penalty_bytes=0,
):
    parent = json.loads(capture.read_text())
    if parent["status"] != "complete" or len(parent["calls"]) != 1:
        raise ValueError("complete single native receiver capture required")
    call = parent["calls"][0]
    with open_arrays(ROOT / call["arrays"], call["arrays_sha256"]) as data:
        _, h, w, k = call["source_shape"]
        source = data["source"].reshape(h, w, k)
    blocks, _, _ = split_tiles(source, 4)
    if case not in (
        "energy-t4",
        "energy-t6",
        "identity-energy-t4",
        "identity-energy-t6",
    ):
        raise ValueError("a supported local energy-budget case required")
    use_haar = not case.startswith("identity")
    tolerance = int(case.rsplit("t", 1)[1])
    selected = select_energy_budget(
        blocks,
        tolerance_bits=tolerance,
        use_haar=use_haar,
        drop_order=drop_order,
        allocator=energy_allocator,
        row_penalty_bytes=row_penalty_bytes,
    )
    transformed = haar(blocks) if use_haar else blocks
    padded = np.pad(transformed.reshape(-1, k), ((0, 0), (0, (-k) % 256)))
    fine, exponents = quantize(padded, 8)
    fine = fine[:, :k].reshape(len(blocks), 16, k)
    exponents = exponents.reshape(len(blocks), 16, -1)
    layout = PacketLayout(16, k)
    packets = [
        pack(layout, q, e, widths)
        for q, e, widths in zip(fine, exponents, selected.widths, strict=True)
    ]
    offsets = directory([len(packet) for packet in packets])
    arena = b"".join(packets)
    decoded = np.zeros_like(fine, dtype=np.float32)
    for group in range(layout.groups):
        # K-major traversal across spatial packets leaves the RHS K order intact.
        for index, packet in enumerate(packets):
            active, codes, effective = read_group(layout, packet, group)
            restored = np.ldexp(codes.astype(np.float32), effective[:, None])
            decoded[index, active, group * 256 : (group + 1) * 256] = restored
    decoded = decoded.reshape(blocks.shape)
    np.testing.assert_array_equal(decoded, selected.values)
    bits_differ = decoded.view(np.uint32) != selected.values.view(np.uint32)
    if np.any(bits_differ & ((decoded != 0) | (selected.values != 0))):
        raise ValueError("nonzero reconstructed coefficient changed bits")
    joint_arrays, joint_call = {}, None
    if selected.joint is not None:
        joint = selected.joint
        for name in (
            "errors",
            "costs",
            "valid",
            "low_modes",
            "high_modes",
            "low_prices",
            "high_prices",
            "evaluations",
            "positive_evaluations",
            "boundary_accepted",
        ):
            joint_arrays["joint_" + name] = getattr(joint, name)
        joint_call = dict(
            shape=[h, w, k, 128],
            trace_prefix="native",
            source_allocator="joint",
            source_row_penalty_bytes=row_penalty_bytes,
            source_drop_admissions=0,
            source_order_comparators=0,
            **joint.inventory(),
        )
    path = output / "roundtrip.npz"
    np.savez_compressed(
        path,
        fine_codes=fine,
        fine_exponents=exponents,
        widths=selected.widths,
        expected_coefficients=selected.values,
        packet_arena=np.frombuffer(arena, np.uint8),
        packet_directory=np.frombuffer(offsets, np.uint8),
        drop_indices=selected.drop_indices,
        omission_upper_error=selected.omission_upper,
        lower_coefficient_norm=selected.lower_norm,
        upper_coefficient_error=selected.upper_error,
        energy_unit_exponent=selected.unit_exponent,
        **joint_arrays,
    )
    return dict(
        parent_report=str(capture.relative_to(ROOT)),
        parent_report_sha256=digest(capture),
        arrays=str(path.relative_to(ROOT)),
        arrays_sha256=digest(path),
        source_shape=call["source_shape"],
        tiles=len(blocks),
        drop_order=drop_order,
        tolerance_bits=tolerance,
        case=case,
        use_haar=use_haar,
        energy_allocator=energy_allocator,
        row_penalty_bytes=row_penalty_bytes,
        joint_call=joint_call,
        ordering=selected.ordering,
        checked_source_values=decoded.size,
        packet_arena_bytes=len(arena),
        directory_valid_bytes=len(offsets),
        directory_aligned64_bytes=align64(len(offsets)),
        finite_coefficients_equal=True,
        nonzero_coefficient_bytes_equal=True,
        zero_sign_changes=int(bits_differ.sum()),
        expected_identity=array_identity(selected.values),
        decoded_identity=array_identity(decoded),
    )


def validate_wire_policy(campaign, witness):
    """Reject a numerical wire witness from another controller or basis."""
    settings = campaign["settings"]
    case = witness.get("case", "energy-t4")
    actual = (
        witness.get("energy_allocator", "admission"),
        witness.get("row_penalty_bytes", 0),
        witness.get("drop_order", "fixed"),
    )
    expected = (
        settings.get("energy_allocator", "admission"),
        settings.get("row_penalty_bytes", 0),
        settings.get("drop_order", "fixed"),
    )
    if actual != expected or case not in {row["case"] for row in campaign["cases"]}:
        raise ValueError("packet witness policy does not match model campaign")
    if witness.get("use_haar", True) != (not case.startswith("identity")):
        raise ValueError("packet witness basis does not match declared case")
    if witness.get("tolerance_bits", 4) != int(case.rsplit("t", 1)[1]):
        raise ValueError("packet witness tolerance does not match declared case")
    return dict(
        case=case,
        energy_allocator=expected[0],
        row_penalty_bytes=expected[1],
        drop_order=expected[2],
    )


def dense_stream_bytes(rows, channels, bits):
    """Strong continuous K-major POT baseline, one burst rounding per strip."""
    return sum(
        align64(rows * (2 + (min(256, channels - start) * bits + 7) // 8))
        for start in range(0, channels, 256)
    )


def price_call(call, widths, tile_size):
    h, w, k, _ = call["shape"]
    tiles = (h // tile_size) * (w // tile_size)
    if widths.shape != (tiles, tile_size**2):
        raise ValueError("saved spatial modes disagree with geometry")
    layout = PacketLayout(tile_size**2, k)
    lengths = [layout.packet_bytes(row) for row in widths]
    index = directory(lengths)
    header_bytes = tiles * 64
    strip_bytes = sum(lengths) - header_bytes
    index_bytes = align64(len(index)) if tiles else 0
    edge_rows = h * w - tiles * tile_size**2
    # Real boundary rows use dense8, kept in separate contiguous K-major strips.
    edge_bytes = dense_stream_bytes(edge_rows, k, 8)
    return dict(
        packed_source_bytes=header_bytes + strip_bytes + index_bytes + edge_bytes,
        coefficient_strip_bytes=strip_bytes,
        mode_header_bytes=header_bytes,
        directory_bytes=index_bytes,
        edge_stream_bytes=edge_bytes,
        cached_mode_directory_bytes=(
            (tiles * ((tile_size**2 * 2 + 7) // 8) + len(index)) if tiles else 0
        ),
        uncached_k_rewalk_bytes=strip_bytes
        + layout.groups * (header_bytes + index_bytes)
        + edge_bytes,
        dense_pot8_bytes=dense_stream_bytes(h * w, k, 8),
        dense_pot6_bytes=dense_stream_bytes(h * w, k, 6),
        dense_pot4_bytes=dense_stream_bytes(h * w, k, 4),
        spatial_packets=tiles,
        k_strips=tiles * layout.groups,
    )


def price_campaign(path):
    parent = json.loads(path.read_text())
    if parent["status"] != "complete":
        raise ValueError("complete spatial model campaign required")
    results = []
    for case in parent["cases"]:
        if "energy-t" not in case["case"]:
            continue
        records = []
        with open_arrays(ROOT / case["arrays"], case["arrays_sha256"]) as arrays:
            for call in case["calls"]:
                costs = price_call(
                    call,
                    arrays[call["trace_prefix"] + "-widths"],
                    parent["settings"]["tile_size"],
                )
                records.append(
                    dict(layer=call["layer"], input_index=call["input_index"], **costs)
                )
        totals = {
            key: sum(row[key] for row in records)
            for key in records[0]
            if key not in ("layer", "input_index", "cached_mode_directory_bytes")
        }
        results.append(
            dict(
                case=case["case"],
                metrics=case["metrics"],
                totals=totals,
                peak_mode_directory_cache_bytes=max(
                    row["cached_mode_directory_bytes"] for row in records
                ),
                calls=records,
            )
        )
    return dict(
        parent_report=str(path.relative_to(ROOT)),
        parent_report_sha256=digest(path),
        cases=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--drop-order", choices=METHODS, default="fixed")
    parser.add_argument(
        "--case",
        choices=("energy-t4", "energy-t6", "identity-energy-t4", "identity-energy-t6"),
        default="energy-t4",
    )
    parser.add_argument(
        "--energy-allocator", choices=("admission", "joint"), default="admission"
    )
    parser.add_argument("--row-penalty-bytes", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parent = json.loads(args.campaign.read_text())
    validate_wire_policy(
        parent,
        dict(
            case=args.case,
            energy_allocator=args.energy_allocator,
            row_penalty_bytes=args.row_penalty_bytes,
            drop_order=args.drop_order,
            tolerance_bits=int(args.case.rsplit("t", 1)[1]),
            use_haar=not args.case.startswith("identity"),
        ),
    )
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "spatial_source_packet.py",
            "spatial_energy_budget.py",
            "spatial_joint_modes.py",
            "bounded_row_order.py",
            "spatial_precision.py",
            "integer_packet_budget.py",
            "integer_precision_budget.py",
            "shared_zero_cohorts.py",
            "linear_pair_storage.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    native = roundtrip(
        args.capture.resolve(),
        args.output,
        drop_order=args.drop_order,
        case=args.case,
        energy_allocator=args.energy_allocator,
        row_penalty_bytes=args.row_penalty_bytes,
    )
    validate_wire_policy(parent, native)
    campaign = price_campaign(args.campaign.resolve())
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            native_roundtrip=native,
            saved_mode_costs=campaign,
            limitations=[
                "Only the one captured source is actually encoded; full-model ledgers use saved modes/geometry",
                "Integer codes preserve nonzero coefficients exactly but erase a possible negative-zero sign",
                "Cached read totals load mode headers/directory once; uncached rewalk reloads them for every K group",
                "Dense POT controls use continuous K-major streams without adaptive headers or packet directories",
                "Directory/cache logic, encoder/decoder throughput, banking, output inverse, observer and RHS service are not a cycle/energy model",
                "The packet format still requires producer placement to save earlier source writes",
                "Inherited classification metrics are not a packed full-model inference rerun or new quality measurement",
            ],
        ),
    )
    print("actual native roundtrip", native, flush=True)
    for row in campaign["cases"]:
        print(row["case"], row["totals"], flush=True)


if __name__ == "__main__":
    main()
