#!/usr/bin/env python3
"""Independently audit preserved posterior-precision sample campaigns."""

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
import numpy as np
from safetensors import safe_open

from activation_pilot import ROOT, digest, revision, write_json
from activation_refinement_numpy_audit import audit_pair, prepare
from report_headroom_temporal import verify_source


def audit(directory, capture_directory):
    report_path = directory / "report.json"
    report = json.loads(report_path.read_text())
    capture_path = capture_directory / "report.json"
    capture = json.loads(capture_path.read_text())
    if (
        report["status"] != "complete"
        or report["kind"] != "posterior-activation-precision-window-screen"
    ):
        raise ValueError("complete posterior activation screen required")
    if (
        digest(capture_path) != report["capture_sha256"]
        or report["checkpoint"] != capture["checkpoint"]
    ):
        raise ValueError("matched immutable capture/checkpoint required")
    verify_source(report, ROOT)
    verify_source(capture, ROOT)
    settings = report["settings"]
    if any(
        settings[key] != value
        for key, value in {
            "source_bits": 8,
            "weight_bits": 7,
            "source_K": 256,
            "high_K": 128,
            "N": 128,
        }.items()
    ):
        raise ValueError("declared A8/W7 and K256/K128/N128 contract changed")
    checkpoint = report["checkpoint"]
    file = Path(
        hf_hub_download(
            checkpoint["repository"],
            "vae/diffusion_pytorch_model.safetensors",
            revision=checkpoint["revision"],
            local_files_only=True,
        )
    )
    if (
        digest(file)
        != checkpoint["files_sha256"]["vae/diffusion_pytorch_model.safetensors"]
    ):
        raise ValueError("checkpoint changed")
    declared = {}
    for row in report["rows"]:
        key = (row["call"], row["pair"])
        sub = (row["window"], row["policy"], row["tolerance"])
        if sub in declared.setdefault(key, {}):
            raise ValueError("duplicate policy record")
        declared[key][sub] = row
    norm_records = {}
    for record in report["prepared_norms"]:
        window = record["first_output"] // 128
        if window in norm_records.setdefault(record["layer"], {}):
            raise ValueError("duplicate prepared coefficient window")
        norm_records[record["layer"]][window] = record
    checked = 0
    evidence_seen = set()
    prepared = {}
    with safe_open(file, framework="pt", device="cpu") as weights:
        for entry in report["evidence"]:
            index, pair, layer = entry["call"], entry["pair"], entry["layer"]
            key = (index, pair)
            if key in evidence_seen:
                raise ValueError("duplicate operand pair")
            evidence_seen.add(key)
            call = capture["calls"][index]
            if call["layer"] != layer:
                raise ValueError("native layer identity changed")
            native = capture_directory / call["arrays"]
            preserved = directory / entry["file"]
            if (
                digest(native) != call["arrays_sha256"]
                or digest(preserved) != entry["sha256"]
            ):
                raise ValueError("immutable arrays changed")
            channels = call["input_shape"][1]
            with np.load(native, allow_pickle=False) as data:
                values = (
                    data["source"][pair]
                    .reshape(4, -1, channels, 3, 3)
                    .transpose(0, 1, 3, 4, 2)
                    .reshape(4, -1, 9 * channels)
                )
            if layer not in prepared:
                # Loading BF16 model values only; every quantization/product/bound
                # and decision below is independently rebuilt using NumPy.
                value = (
                    weights.get_tensor("decoder." + layer + ".weight")
                    .bfloat16()
                    .float()
                    .numpy()
                )
                prepared[layer] = prepare(value)
            expected_windows = len(prepared[layer][1])
            expected_modes = 4 if settings["spectral_oracle"] else 3
            expected = expected_windows * expected_modes * len(settings["tolerances"])
            if len(declared[key]) != expected:
                raise ValueError("missing or additional policy records")
            with np.load(preserved, allow_pickle=False) as data:
                checked += audit_pair(
                    values,
                    data,
                    prepared[layer],
                    norm_records[layer],
                    settings,
                    declared[key],
                )
    if checked != len(report["rows"]) or evidence_seen != set(declared):
        raise ValueError("incomplete independent policy coverage")
    return {
        "campaign": directory.name,
        "report_sha256": digest(report_path),
        "policy_records": checked,
        "native_calls": len({item[0] for item in evidence_seen}),
        "native_layers": len(prepared),
        "paired_operands": len(evidence_seen),
        "status": "all NumPy codes, coefficients, products, bounds, masks and work counts agree",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.campaign, args.capture)
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {
        "schema": 1,
        "experiments": revision(ROOT),
        "source_sha256": {
            name: digest(ROOT / "scripts" / name)
            for name in (
                "report_activation_refinement.py",
                "activation_refinement_numpy_audit.py",
            )
        },
        "result": result,
        "limitations": [
            "Verifies a real-product sample screen; not device-rounding certification or whole-network quality",
            "Physical vector counts exclude observer, switching and traffic costs",
        ],
    }
    write_json(args.output / "summary.json", summary)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
