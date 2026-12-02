#!/usr/bin/env python3
"""Check complete LTX output evidence and geometry using NumPy/stdlib only.

Recomputes metrics, storage views, output tiling and dense issue/payload counts.
Encoded weights bind to the separately audited local control campaign. Whole
decoder arithmetic and actual zero flags are inherited, not independently run.
"""

import argparse
import json
from math import ceil, prod
from pathlib import Path
import subprocess

import numpy as np

from array_evidence_audit import (
    audit_fields,
    digest,
    image_conversion,
    reconstruction_metrics,
    scalar_metrics,
)
from campaign_source_audit import verify_source
from ltx_capture_data import attachment, baseline, load


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "audit_ltx_encoded_decoder.py",
    "array_evidence_audit.py",
    "campaign_source_audit.py",
    "ltx_capture_data.py",
)


def images(raw):
    frames = np.stack(
        [raw[b, :, t] for b in range(len(raw)) for t in range(raw.shape[2])]
    )
    return image_conversion(frames)


def same_bytes(actual, expected):
    return (
        actual.shape == expected.shape
        and actual.dtype == expected.dtype
        and actual.tobytes() == expected.tobytes()
    )


def check_work(row, original, tile_batch, label):
    batch, channels = row["input_shape"][:2]
    _, outputs, time, height, width = row["output_shape"]
    hybrid = label == "c256-hybrid" and channels == 256
    scheme = "temporal-f2-spatial-sfc46" if hybrid else "spatial-sfc46"
    if (
        row["scheme"] != scheme
        or row["input_shape"] != original["input_shape"]
        or row["output_shape"] != original["output_shape"]
    ):
        raise ValueError(
            "convolution shape or fixed path differs from the native inventory"
        )
    spatial_regions = batch * ceil(height / 4) * ceil(width / 4)
    primary = spatial_regions * (time // 2 if hybrid else time)
    tail = spatial_regions * (time % 2) if hybrid else 0
    planes = 184 if hybrid else 46
    groups = ceil(channels / 256) if hybrid else ceil(3 * channels / 256)
    tail_groups = ceil(3 * channels / 256)
    panels = ceil(outputs / 128)
    primary_groups = planes * primary * groups
    trailing_groups = 46 * tail * tail_groups
    main_batch, tail_batch = min(primary, tile_batch), min(tail, tile_batch)
    weights = [(planes, groups)] + ([(46, tail_groups)] if hybrid else [])
    expected = dict(
        K=256,
        N=128,
        temporal_tile=2 if hybrid else 1,
        temporal_tail_frames=time % 2 if hybrid else 0,
        spatial_tail=[height % 4, width % 4],
        tile_batch=tile_batch,
        tile_batches=ceil(primary / tile_batch) + ceil(tail / tile_batch),
        maximum_patch_batch=max(main_batch, tail_batch),
        maximum_patch_bytes=max(
            main_batch * channels * (4 if hybrid else 3), tail_batch * channels * 3
        )
        * 36
        * 2,
        padded_source_bytes=batch
        * channels
        * (time + 2)
        * (ceil(height / 4) * 4 + 2)
        * (ceil(width / 4) * 4 + 2)
        * 2,
        padded_output_bytes=batch
        * outputs
        * time
        * ceil(height / 4)
        * 4
        * ceil(width / 4)
        * 4
        * 2,
        valid_output_scalars=prod(row["output_shape"]),
        evaluated_output_scalars=batch
        * outputs
        * time
        * ceil(height / 4)
        * ceil(width / 4)
        * 16,
        paired_regions=primary if hybrid else 0,
        single_frame_regions=tail if hybrid else primary,
        activation_groups=primary_groups + trailing_groups,
        activation_scale_logical_bits=32 * (primary_groups + trailing_groups),
        integer_partial_vectors=(primary_groups + trailing_groups) * panels,
        primary_integer_partial_vectors=primary_groups * panels,
        tail_integer_partial_vectors=trailing_groups * panels,
        output_dequant_scalar_multiplications=2
        * (primary_groups + trailing_groups)
        * outputs,
        prepared_weight_code_bytes=sum(p * g * 256 * outputs for p, g in weights),
        prepared_weight_scale_bytes=sum(p * g * outputs * 4 for p, g in weights),
        prepared_rhs_flag_bytes=sum(p * g * panels for p, g in weights),
        maximum_padded_transformed_source_bytes=max(
            planes * main_batch * groups, 46 * tail_batch * tail_groups
        )
        * 256
        * 4,
        maximum_encoded_source_bytes=max(
            planes * main_batch * groups, 46 * tail_batch * tail_groups
        )
        * (256 + 4),
        maximum_plane_product_bytes=max(planes * main_batch, 46 * tail_batch)
        * outputs
        * 4,
        maximum_inverse_output_bytes=max(main_batch * (2 if hybrid else 1), tail_batch)
        * outputs
        * 16
        * 4,
        native_dense_macs=prod(row["output_shape"]) * channels * 27,
        mathematical_output_scalars=prod(row["output_shape"]),
        input_dtype="torch.bfloat16",
        output_dtype="torch.bfloat16",
        tail_scheme="spatial-sfc46" if hybrid else None,
        inverse_graph="default",
        activation_format="linear-int8",
        weight_format="linear-int8",
    )
    expected["spatial_padded_output_scalars"] = (
        expected["evaluated_output_scalars"] - expected["valid_output_scalars"]
    )
    for key, value in expected.items():
        if row[key] != value:
            raise ValueError(
                f"convolution work differs from independent geometry: {key}: {row[key]} != {value}"
            )
    conditional = row["conditional_zero_gated_vectors"]
    if (
        type(conditional) is not int
        or not 0 <= conditional <= expected["integer_partial_vectors"]
    ):
        raise ValueError("conditional zero-gated count is outside its dense bound")
    return expected["integer_partial_vectors"]


def check_weights(case, known):
    names = list(dict.fromkeys(row["layer"] for row in case["calls"]))
    if [row["layer"] for row in case["weight_preparation"]] != names:
        raise ValueError("prepared weights differ from actual first-use layer order")
    count = 0
    for row in case["weight_preparation"]:
        hybrid = (
            case["case"] == "c256-hybrid" and known[row["layer"]]["channels"] == 256
        )
        schemes = (
            ["temporal-f2-spatial-sfc46", "spatial-sfc46"]
            if hybrid
            else ["spatial-sfc46"]
        )
        if [plan["scheme"] for plan in row["plans"]] != schemes:
            raise ValueError("prepared primary/tail representation inventory differs")
        for plan in row["plans"]:
            expected = known[row["layer"]]["identities"][plan["scheme"]]
            if plan["encoded_weight_identities"] != expected:
                raise ValueError(
                    "full-decoder encoded weights differ from the audited local control"
                )
            count += 2
    return count


def audit(args):
    source = json.loads((args.campaign / "report.json").read_text())
    verify_source(source, ROOT)
    capture = load(args.capture, parent=args.parent)
    verify_source(capture.report, ROOT)
    controls = json.loads((args.encoded_controls / "report.json").read_text())
    verify_source(controls, ROOT)
    control_audit = json.loads(args.encoded_audit.read_text())
    verify_source(control_audit, ROOT)
    if (
        source.get("schema") != 1
        or source.get("kind") != "ltx-encoded-full-decoder"
        or not capture.report.get("capture_matches_native_bytes")
        or source["capture_report_sha256"] != digest(args.capture / "report.json")
        or source["parent_report_sha256"]
        != (digest(args.parent / "report.json") if args.parent else None)
        or source["baseline_arrays_sha256"]
        != capture.report["baseline"]["arrays_sha256"]
        or source["checkpoint"] != capture.report["checkpoint"]
        or source["checkpoint"] != controls["checkpoint"]
        or source["engine"]["dirty"]
        or control_audit["campaign_report_sha256"]
        != digest(args.encoded_controls / "report.json")
        or len(control_audit["operators"]) != len(controls["operators"])
    ):
        raise ValueError(
            "complete native and independently audited encoded weight inputs must match"
        )
    installed = args.campaign / "installed_autoencoder_kl_ltx.py"
    if (
        digest(installed) != source["installed_source_sha256"]
        or digest(installed) != capture.report["installed_source_sha256"]
    ):
        raise ValueError("installed LTX implementation differs from the native graph")
    labels = [row["case"] for row in source["cases"]]
    if (
        labels != source["settings"]["cases"]
        or not labels
        or labels[0] != "original"
        or len(set(labels)) != len(labels)
        or any(
            label not in ("original", "spatial-sfc46", "c256-hybrid")
            for label in labels
        )
    ):
        raise ValueError("complete unique original-first case inventory required")
    native_data = baseline(capture)
    native = native_data["native_output"]
    expected_images = images(native)
    expected_calls = [row for row in capture.report["calls"] if row["eligible"]]
    known = {
        row["layer"]: dict(
            channels=row["channels"],
            identities={
                case["scheme"]: case["encoded_weight_identities"]
                for case in row["schemes"]
            },
        )
        for row in controls["operators"]
        if not row["excluded"]
    }
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("clean committed independent auditor sources required")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        schema=1,
        kind="ltx-encoded-full-decoder-audit",
        status="running",
        experiments=dict(
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            dirty=False,
        ),
        source_sha256={name: digest(ROOT / "scripts" / name) for name in SOURCES},
        campaign_report_sha256=digest(args.campaign / "report.json"),
        capture_report_sha256=digest(args.capture / "report.json"),
        encoded_controls_report_sha256=digest(args.encoded_controls / "report.json"),
        encoded_audit_sha256=digest(args.encoded_audit),
        cases=[],
        checks=[
            "Original native output byte identity and lossless finite BF16 storage views",
            "BF16 image arithmetic/frame order and raw/image metrics",
            "Source-RGB reconstruction fidelity and explicit error cross terms",
            "Actual layer inventory, temporal/spatial tail geometry, dense issue and tensor-payload counts",
            "Prepared encoded weight identities against the separately audited local controls",
        ],
        limitations=[
            "Whole-decoder arithmetic and actual zero flags are inherited, not independently executed",
            "Conditional zero counts are checked only against their independently derived dense bound",
            "Image fidelity on one native reconstruction is not representative generative-task quality",
            "No target timing, physical transfers, energy or SRAM schedule is established",
        ],
    )
    path = args.output / "report.json"
    for case in source["cases"]:
        if case["status"] != "complete" or len(case["calls"]) != len(expected_calls):
            raise ValueError("case or convolution inventory is incomplete")
        arrays = attachment(args.campaign, case["arrays"], case["arrays_sha256"])
        if set(arrays) != {"raw", "images"}:
            raise ValueError("raw and image output arrays required")
        raw = arrays["raw"]
        if (
            raw.shape != native.shape
            or raw.dtype != np.float32
            or not np.isfinite(raw).all()
            or (raw.view(np.uint32) & 0xFFFF).any()
        ):
            raise ValueError(
                "finite lossless BF16 output view matching native shape required"
            )
        converted = images(raw)
        if not same_bytes(converted, arrays["images"]):
            raise ValueError("stored images differ from BF16 postprocessing")
        audit_fields(scalar_metrics(raw, native), case["raw_vs_original"])
        audit_fields(
            scalar_metrics(converted, expected_images), case["image_vs_original"]
        )
        if case["matches_reference_bytes"] != same_bytes(raw, native):
            raise ValueError("raw byte-identity claim differs from actual values")
        if case["case"] == "original" and not same_bytes(raw, native):
            raise ValueError("unchanged decoder differs from native bytes")
        vectors = 0
        for row, original in zip(case["calls"], expected_calls):
            if any(
                row[key] != original[key]
                for key in ("layer", "input_shape", "output_shape")
            ):
                raise ValueError(
                    "actual call identity or shape differs from native capture"
                )
            if case["case"] != "original":
                vectors += check_work(
                    row, original, source["settings"]["tile_batch"], case["case"]
                )
        identities = check_weights(case, known) if case["case"] != "original" else 0
        report["cases"].append(
            dict(
                case=case["case"],
                convolution_calls=len(case["calls"]),
                checked_output_values=raw.size,
                checked_weight_identities=identities,
                dense_integer_partial_vectors=vectors,
                reconstruction=reconstruction_metrics(
                    converted, expected_images, native_data["rgb"]
                ),
            )
        )
        path.write_text(json.dumps(report, indent=2) + "\n")
        print("PASS", case["case"], raw.size, vectors, identities, flush=True)
    report["status"] = "complete"
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--encoded-controls", type=Path, required=True)
    parser.add_argument("--encoded-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
