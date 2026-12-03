#!/usr/bin/env python3
"""Independently replay local LTX INT8/FP8 format comparisons.

Torch/safetensors only widen cached BF16 checkpoint values. NumPy code-table
rounding and FP64 products replay every preserved local case. Native trajectories,
hardware partial arithmetic, final quality and energy are not certified here.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from array_evidence_audit import array_identity, digest
from campaign_source_audit import verify_source
from experiment_evidence import (
    complete_report,
    local_checkpoint,
    save_report,
    source_provenance,
)
from fp8_reference_audit import integer_sources, integer_weight, source, weight
from ltx_decoder_capture import REPOSITORY, REVISION

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def arrays(directory, entry):
    relative = Path(entry["arrays"])
    require(
        not relative.is_absolute() and ".." not in relative.parts, "unsafe input path"
    )
    path = directory / relative
    require(digest(path) == entry["arrays_sha256"], "input array container changed")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def exact(actual, expected, message):
    require(
        actual.shape == expected.shape
        and actual.dtype == expected.dtype
        and actual.tobytes() == expected.tobytes(),
        message,
    )


def close(actual, expected, message):
    require(
        actual.shape == expected.shape
        and np.isfinite(actual).all()
        and np.isfinite(expected).all()
        and np.allclose(actual, expected, rtol=2e-12, atol=1e-14),
        message,
    )


def call_key(entry):
    return entry["checkpoint_key"], entry["step"], entry["block"], entry["operation"]


def run(args):
    capture = complete_report(args.capture)
    probe = complete_report(args.probe)
    parent_audit = complete_report(args.probe_audit)
    evidence = complete_report(args.evidence)
    require(
        capture["native_repeat_matches_bytes"]
        and parent_audit["probe_report_sha256"] == digest(args.probe / "report.json")
        and evidence["probe_audit_sha256"] == digest(args.probe_audit / "report.json")
        and evidence["probe_report_sha256"] == digest(args.probe / "report.json")
        and evidence["capture_report_sha256"] == digest(args.capture / "report.json")
        and probe["capture_report_sha256"] == digest(args.capture / "report.json"),
        "matching native/probe/independent evidence chain required",
    )
    verify_source(evidence, ROOT)
    source_info = source_provenance(
        ROOT,
        (
            "audit_ltx_projection_formats.py",
            "fp8_reference_audit.py",
            "experiment_evidence.py",
            "campaign_source_audit.py",
            "array_evidence_audit.py",
            "ltx_decoder_capture.py",
        ),
    )
    expected_calls = {call_key(c): c for c in capture["calls"]}
    require(len(expected_calls) == len(capture["calls"]), "duplicate native call")
    require(
        len(evidence["calls"]) == len(expected_calls)
        and {call_key(c) for c in evidence["calls"]} == set(expected_calls),
        "format comparison does not cover every captured call",
    )
    require(
        len(evidence["weights"]) == len(probe["weights"])
        and [w["key"] for w in evidence["weights"]]
        == [w["checkpoint_key"] for w in probe["weights"]],
        "format weight inventory or coordinate order differs",
    )
    checkpoint = local_checkpoint(REPOSITORY, REVISION, args.checkpoint)
    mapping = json.loads(
        (
            checkpoint / "transformer/diffusion_pytorch_model.safetensors.index.json"
        ).read_text()
    )["weight_map"]
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "scope": __doc__,
        **source_info,
        "evidence_report_sha256": digest(args.evidence / "report.json"),
        "capture_report_sha256": digest(args.capture / "report.json"),
        "weights_checked": 0,
        "calls_checked": 0,
        "rows_checked": 0,
        "source_values_checked": 0,
        "rng_values_checked": 0,
        "output_values_checked": 0,
        "summaries": {},
        "fp8_group_output_differences": {},
        "limitations": [
            "Native source rows and their parent trajectory are inherited",
            "FP64 products are research references, not target accumulator emulation",
            "Local gated error does not establish final task quality or energy",
            "INT8-weight/FP8-source mixed diagnostic is not a declared supported native format",
        ],
    }
    target = args.output / "report.json"
    save_report(target, report)
    try:
        for wi, entry in enumerate(evidence["weights"]):
            key = entry["key"]
            with safe_open(
                checkpoint / "transformer" / mapping[key], framework="pt", device="cpu"
            ) as reader:
                original = reader.get_tensor(key)
                require(
                    original.dtype == torch.bfloat16,
                    "cached weight storage type differs",
                )
                native = original.float().numpy()
            require(
                array_identity(native) == entry["native_identity"],
                "native checkpoint values differ",
            )
            integer = integer_weight(native)
            require(
                array_identity(integer.T) == entry["int8_identity"],
                "INT8 weight replay differs",
            )
            f256, s256, _ = weight(native)
            f128, s128, _ = weight(native, group=128)
            f32, s32, _ = source(native, group=32)
            for label, reconstructed, scales in [
                ("256", f256, s256),
                ("128", f128, s128),
                ("32", f32, s32),
            ]:
                require(
                    array_identity(reconstructed) == entry[f"fp8_{label}_identity"],
                    "FP8 weight reconstruction differs",
                )
                require(
                    array_identity(scales) == entry[f"fp8_{label}_scales"],
                    "FP8 weight scale metadata differs",
                )
            receivers = {
                "native": native.astype(np.float64).T.copy(),
                "w8": integer.T.copy(),
                "fp8-256": f256.astype(np.float64).T.copy(),
                "fp8-128": f128.astype(np.float64).T.copy(),
                "fp8-32": f32.astype(np.float64).T.copy(),
            }
            for entry_call in [
                c for c in evidence["calls"] if c["checkpoint_key"] == key
            ]:
                native_call = expected_calls[call_key(entry_call)]
                require(
                    entry_call["capture_arrays"] == native_call["arrays"]
                    and entry_call["capture_arrays_sha256"]
                    == native_call["arrays_sha256"],
                    "format/native source link differs",
                )
                inputs = arrays(args.capture, native_call)
                stored = arrays(args.evidence, entry_call)
                values = inputs["source_rows"].astype(np.float64)
                expected_reference = values @ receivers["native"]
                close(
                    expected_reference,
                    stored["reference"],
                    "native FP64 product differs",
                )
                rne, stochastic, random, threshold = integer_sources(
                    values, [evidence["seed"], wi, entry_call["step"]]
                )
                for label, value in [
                    ("source_int8_rne", rne),
                    ("source_int8_sr16", stochastic),
                    ("sr16_random", random),
                    ("sr16_threshold", threshold),
                ]:
                    exact(
                        value,
                        stored[label],
                        "integer source or coordinate RNG replay differs",
                    )
                a256, sa256, _ = source(values)
                a128, sa128, _ = source(values, group=128)
                a32, sa32, _ = source(values, group=32)
                for label, encoded, scale in [
                    ("256", a256, sa256),
                    ("128", a128, sa128),
                    ("32", a32, sa32),
                ]:
                    exact(
                        encoded,
                        stored[f"source_fp8_{label}"],
                        "FP8 source reconstruction differs",
                    )
                    exact(
                        scale,
                        stored[f"source_scale{label}"],
                        "FP8 source scale differs",
                    )
                candidates = {
                    "w8-a16": values @ receivers["w8"],
                    "w8-a8-rne": rne @ receivers["w8"],
                    "w8-a8-sr16": stochastic @ receivers["w8"],
                    "fp8-a16": values @ receivers["fp8-256"],
                    "fp8-a8-256": a256.astype(np.float64) @ receivers["fp8-256"],
                    "w8-afp8-256": a256.astype(np.float64) @ receivers["w8"],
                    "fp8-a8-128": a128.astype(np.float64) @ receivers["fp8-128"],
                    "fp8-a8-32": a32.astype(np.float64) @ receivers["fp8-32"],
                }
                norm = np.sum(inputs["skip_rows"].astype(np.float64) ** 2, axis=1)
                require(
                    np.all(norm > 0),
                    "positive carried residual required by relative metrics",
                )
                gate = inputs["gate_rows"].astype(np.float64)
                for label, output in candidates.items():
                    close(output, stored[label], "format receiving product differs")
                    squared = np.sum(
                        ((output - expected_reference) * gate) ** 2, axis=1
                    )
                    metrics = entry_call["metrics"][label]
                    close(
                        squared,
                        np.asarray(metrics["gated_error_squared"]),
                        "gated error differs",
                    )
                    close(
                        norm,
                        np.asarray(metrics["residual_squared"]),
                        "residual norm differs",
                    )
                    close(
                        np.sqrt(squared / norm),
                        np.asarray(metrics["residual_relative_rms"]),
                        "local relative metric differs",
                    )
                    group = (
                        report["summaries"]
                        .setdefault(entry_call["operation"], {})
                        .setdefault(
                            label,
                            {
                                "gated_error_squared": 0.0,
                                "residual_squared": 0.0,
                                "rows": 0,
                            },
                        )
                    )
                    group["gated_error_squared"] += float(squared.sum())
                    group["residual_squared"] += float(norm.sum())
                    group["rows"] += len(values)
                    report["output_values_checked"] += output.size
                for label in ["128", "32"]:
                    difference = (
                        candidates["fp8-a8-" + label] - candidates["fp8-a8-256"]
                    )
                    counts = report["fp8_group_output_differences"].setdefault(
                        label,
                        {
                            "values": 0,
                            "nonidentical_values": 0,
                            "max_absolute_difference": 0.0,
                        },
                    )
                    counts["values"] += difference.size
                    counts["nonidentical_values"] += int(np.count_nonzero(difference))
                    counts["max_absolute_difference"] = max(
                        counts["max_absolute_difference"],
                        float(np.max(np.abs(difference))),
                    )
                report["calls_checked"] += 1
                report["rows_checked"] += len(values)
                report["source_values_checked"] += 5 * values.size
                report["rng_values_checked"] += 2 * values.size
            report["weights_checked"] += 1
            save_report(target, report)
            print("WEIGHT", wi, key, "CALLS", report["calls_checked"], flush=True)
            del receivers, native, integer, f256, f128, f32, original
        report["status"] = "complete"
        save_report(target, report)
    except Exception as error:
        report.update(
            status="failed",
            failure={"type": type(error).__name__, "message": str(error)},
        )
        save_report(target, report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "probe", "probe-audit", "evidence", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
