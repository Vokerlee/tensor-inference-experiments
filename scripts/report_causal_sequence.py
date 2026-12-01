#!/usr/bin/env python3
"""Audit complete causal-cache sequences and regenerate per-frame diagnostics."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from backend_replay import BACKENDS, IDENTITY, settings
from encoded_history_replay import audit_calls as source9_geometry
from packed_history_audit import audit_state, audit_work
from report_headroom_temporal import validate_reference, verify_source
from report_source_codec import case_arrays, load_archives
from report_wan_temporal import video_images
from report_winograd import scalar_metrics, write_table


CACHE_OPTIONS = {"cache_bits", "cache_plain_int8", "packed_cache_receiver"}


def reference_key(report):
    configuration = {
        key: value
        for key, value in settings(report).items()
        if key not in CACHE_OPTIONS
    }
    return json.dumps(configuration, sort_keys=True)


def frame_rows(campaign, case, arrays, native, control):
    if arrays["raw"].shape != native.shape or control["raw"].shape != native.shape:
        raise ValueError("matched complete sequence geometry required")
    native_images = video_images(native)
    frames = native.shape[2]
    result = []
    for frame in range(frames):
        metrics = scalar_metrics(arrays["images"][:, frame], native_images[:, frame])
        raw = scalar_metrics(arrays["raw"][:, :, frame], native[:, :, frame])
        reference = scalar_metrics(
            arrays["images"][:, frame], control["images"][:, frame]
        )
        result.append(
            {
                "campaign": campaign,
                "case": case,
                "frame": frame,
                "image_rmse_vs_native": metrics["rmse"],
                "image_psnr_vs_native": metrics["psnr_unit_range"],
                "image_maximum_vs_native": metrics["maximum_absolute_error"],
                "raw_rmse_vs_native": raw["rmse"],
                "raw_mean_error_vs_native": raw["mean_error"],
                "image_rmse_vs_source9": reference["rmse"],
                "image_psnr_vs_source9": reference["psnr_unit_range"],
                "image_bytes_equal_source9": arrays["images"][:, frame].tobytes()
                == control["images"][:, frame].tobytes(),
            }
        )
    return result


def generate(archives, capture_archive, output):
    reports, attachments, provenance = load_archives([*archives, capture_archive])
    captures = [
        (name, entry, report)
        for name, entry, report in reports
        if report.get("kind") == "wan-real-video-causal-capture"
    ]
    actual = [
        (name, report)
        for name, _, report in reports
        if report.get("kind") == "wan-encoded-history-decoder"
    ]
    if len(captures) != 1 or not actual:
        raise ValueError("one native capture and encoded sequence campaigns required")
    capture_name, capture_entry, capture = captures[0]
    root = Path(__file__).resolve().parents[1]
    verify_source(capture, root)
    baseline = attachments[f"{capture_name}/baseline.npz"]
    if (
        hashlib.sha256(baseline.read_bytes()).hexdigest()
        != capture["baseline"]["sha256"]
    ):
        raise ValueError("native sequence array changed")
    with np.load(baseline, allow_pickle=False) as data:
        native = data["raw"].copy()
    layers = sorted(
        {
            row["layer"]
            for row in capture["calls"]
            if row["temporal_candidate"] and row["layer"].endswith((".conv1", ".conv2"))
        }
    )
    controls, loaded = {}, {}
    for name, report in actual:
        verify_source(report, root)
        validate_reference(report, capture, capture_entry)
        if (
            report["engine"]["dirty"]
            or any(settings(report)[key] != "engine" for key in BACKENDS)
            or not re.fullmatch(
                "[0-9a-f]{64}", report.get("product_library_sha256", "")
            )
        ):
            raise ValueError(
                "clean explicit native products/encoder/receiver and library fingerprint required"
            )
        loaded[name] = {
            case["case"]: case_arrays(case, attachments, native)
            for case in report["cases"]
        }
        configuration = settings(report)
        if configuration["cache_bits"] == 8 and not configuration["cache_plain_int8"]:
            key = reference_key(report)
            if key in controls:
                raise ValueError(
                    "unique source9 control per numerical configuration required"
                )
            controls[key] = (name, report)
    frames, cases, ledgers = [], [], []
    for name, report in actual:
        control_name, control_report = controls[reference_key(report)]
        if any(
            report.get(field) != control_report.get(field)
            for field in (*IDENTITY, "engine", "product_library_sha256")
        ):
            raise ValueError("matched source9 workload and implementation required")
        control_cases = {case["case"]: case for case in control_report["cases"]}
        configuration = settings(report)
        source9 = name == control_name
        for case in report["cases"]:
            control = control_cases[case["case"]]
            if case.get("weight_preparation") != control.get("weight_preparation"):
                raise ValueError("matched prepared weights required")
            # With a self-reference this checks only independent source9 state
            # formulas. Arithmetic work is checked separately against the native
            # capture below; no raw-history implementation identity is inferred.
            state = (
                source9_geometry(case, case, layers)
                if source9
                else audit_state(
                    case,
                    layers,
                    configuration["cache_bits"],
                    packed_receiver=configuration["packed_cache_receiver"],
                )
            )
            audit_work(report, case, capture, layers)
            values = loaded[name][case["case"]]
            reference = loaded[control_name][case["case"]]
            if (
                values["images"][:, :1].tobytes()
                != reference["images"][:, :1].tobytes()
            ):
                raise ValueError("uncached first-frame output changed")
            current_rows = frame_rows(name, case["case"], values, native, reference)
            frames.extend(current_rows)
            cases.append(
                {
                    "campaign": name,
                    "case": case["case"],
                    "source9_control": control_name,
                    "frames": len(current_rows),
                    "native_convolution_calls": len(case["calls"]),
                    "owned_state_ledgers": len(state),
                    "pixel_psnr_vs_native": case["image_vs_original"][
                        "psnr_unit_range"
                    ],
                    "pixel_psnr_vs_source9": scalar_metrics(
                        values["images"], reference["images"]
                    )["psnr_unit_range"],
                    "persistent_payload_bytes": case["encoded_history_state"][
                        "retained_payload_bytes_before_context_release"
                    ],
                    "observed_cache_boundary_bytes": case["encoded_history_state"][
                        "max_observed_cache_bytes_after_encoded_call"
                    ],
                }
            )
            ledgers.extend(
                {"campaign": name, "case": case["case"], **row} for row in state
            )
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "frames.csv", frames)
    write_table(output / "cases.csv", cases)
    write_table(output / "owned-state.csv", ledgers)
    summary = {
        "schema": 1,
        "cases": cases,
        "archive_provenance": provenance,
        "limitations": [
            "Per-frame differences are numeric diagnostics, not generative task or perceptual quality",
            "Native-reference error and additional cache error use separate denominators",
            "Time/content changes confound early/late errors; no cumulative-drift conclusion follows from a curve",
            "Native structural reach and any extra stateful controller must be analyzed separately",
            "Source9 state/work is audited geometrically; no long raw-history byte-identity control is claimed",
            "Capacity boundaries exclude current frames, weights, workspaces, outputs and unseen peaks",
            "No CUDA duration is interpreted as hardware timing or energy",
        ],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(cases), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, action="append", required=True)
    parser.add_argument("--capture-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.archive, args.capture_archive, args.output)


if __name__ == "__main__":
    main()
