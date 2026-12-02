#!/usr/bin/env python3
"""Independently check native LTX capture geometry and local numerical consistency.

Uses NumPy/stdlib only. The conservative native FP32-accumulation/output-rounding
envelope is a consistency check, not bit reproduction or target-device proof.
"""

import argparse
import json
from math import prod
from pathlib import Path
import subprocess

import numpy as np

from array_evidence_audit import digest
from campaign_source_audit import verify_source
from ltx_capture_data import baseline, call, load
from video_input import load as load_video


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "audit_ltx_capture.py",
    "ltx_capture_data.py",
    "array_evidence_audit.py",
    "campaign_source_audit.py",
    "video_input.py",
)


def reference_check(row, data):
    patches, weight, bias, native = [
        data[key] for key in ("patches", "weight", "bias", "native_regions")
    ]
    count = prod(weight.shape[1:])
    tiles = tuple(row["tile"])
    source = np.stack(
        [
            patches[:, :, t : t + 3, y : y + 3, x : x + 3]
            for t, y, x in np.ndindex(*tiles)
        ],
        axis=1,
    )
    source = source.reshape(-1, count).astype(np.float64)
    native = native.transpose(0, 2, 3, 4, 1).reshape(len(source), -1).astype(np.float64)
    eps32 = np.finfo(np.float32).eps
    if (4 * count + 8) * eps32 >= 1:
        raise ValueError("reference envelope requires bounded reduction length")
    gamma32 = (4 * count + 8) * eps32 / (1 - (4 * count + 8) * eps32)
    eps64 = np.finfo(np.float64).eps
    gamma64 = (4 * count + 8) * eps64 / (1 - (4 * count + 8) * eps64)
    output_rounding = {
        "torch.bfloat16": (2.0**-8, 2.0**-133),
        "torch.float16": (2.0**-11, 2.0**-24),
        "torch.float32": (2.0**-24, 2.0**-149),
    }
    unit, tiny = output_rounding[row["output_dtype"]]
    maximum_fraction = 0.0
    maximum_error = 0.0
    for first in range(0, len(weight), 128):
        coefficients = (
            weight[first : first + 128].reshape(-1, count).T.astype(np.float64)
        )
        exact = source @ coefficients + bias[None, first : first + 128]
        absolute = np.abs(source) @ np.abs(coefficients) + np.abs(
            bias[None, first : first + 128]
        )
        if (absolute >= np.finfo(np.float32).max).any():
            raise ValueError(
                "captured reference exceeds finite FP32 accumulation envelope"
            )
        bound = (gamma32 + unit * (1 + gamma32) + gamma64) * absolute
        bound += (4 * count + 8) * np.finfo(np.float32).tiny + tiny
        error = np.abs(exact - native[:, first : first + 128])
        if not (error <= bound).all():
            raise ValueError(
                "native region is inconsistent with captured convolution operands"
            )
        maximum_fraction = max(maximum_fraction, float(np.max(error / bound)))
        maximum_error = max(maximum_error, float(error.max()))
    return dict(
        reference_values=native.size,
        maximum_absolute_reference_error=maximum_error,
        maximum_fraction_of_consistency_envelope=maximum_fraction,
    )


def geometry_check(row, data):
    shape = row["output_shape"]
    macs = prod(shape) * (row["input_shape"][1] // row["groups"]) * prod(row["kernel"])
    if macs != row["macs"]:
        raise ValueError("native convolution MAC denominator differs from geometry")
    eligible = (
        row["kernel"] == [3, 3, 3]
        and row["stride"] == row["dilation"] == [1, 1, 1]
        and row["groups"] == 1
        and row["padding_mode"] == "zeros"
        and isinstance(row["module_padding"], list)
    )
    if eligible != row["eligible"]:
        raise ValueError("region eligibility differs from convolution geometry")
    if not eligible:
        if row["samples"] or data:
            raise ValueError("unsupported convolution has sampled arrays")
        return macs
    tile = row["tile"]
    grid = (shape[0], *(size // step for size, step in zip(shape[2:], tile)))
    if (
        row["complete_regions"] != prod(grid)
        or row["unpaired_frames"] != shape[2] % tile[0]
        or row["spatial_tail"] != [shape[3] % tile[1], shape[4] % tile[2]]
    ):
        raise ValueError("complete-region coverage or tails disagree with geometry")
    padded = [
        row["input_shape"][i + 2] + 2 * row["module_padding"][i] for i in range(3)
    ]
    if row["padded_source_shape"] != row["input_shape"][:2] + padded or padded != [
        size + 2 for size in shape[2:]
    ]:
        raise ValueError(
            "captured source padding differs from dense convolution geometry"
        )
    if not row["samples"]:
        if prod(grid):
            raise ValueError("complete output grid has no recorded samples")
        return macs
    count = row["samples"]
    denominator = max(count - 1, 1)
    expected = []
    for index in range(count):
        quotient, remainder = divmod(index * (prod(grid) - 1), denominator)
        if 2 * remainder > denominator or (
            2 * remainder == denominator and quotient % 2
        ):
            quotient += 1
        b, t, y, x = map(int, np.unravel_index(quotient, grid))
        expected.append([b, t * tile[0], y * tile[1], x * tile[2]])
    if not np.array_equal(data["positions"], expected):
        raise ValueError(
            "sample positions differ from deterministic complete-region indices"
        )
    for key, dtype in (
        ("patches", row["source_dtype"]),
        ("native_regions", row["output_dtype"]),
        ("weight", row["weight_dtype"]),
        ("bias", row["weight_dtype"]),
    ):
        values = data[key]
        if dtype == "torch.bfloat16" and (values.view(np.uint32) & 0xFFFF).any():
            raise ValueError("FP32 view does not preserve declared BF16 values")
        if dtype == "torch.float16" and not np.array_equal(
            values.astype(np.float16).astype(np.float32), values
        ):
            raise ValueError("FP32 view does not preserve declared FP16 values")
    return macs


def audit(directory, parent, output):
    capture = load(directory, parent=parent)
    report = capture.report
    verify_source(report, ROOT)
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("committed clean audit sources required")
    source_settings = report["settings"]
    load_video(
        capture.directory,
        frames=source_settings["frames"],
        height=source_settings["source_height"],
        width=source_settings["source_width"],
    )
    if (
        digest(capture.directory / "frames.rgb") != report["original_frames_sha256"]
        or digest(capture.directory / "installed_autoencoder_kl_ltx.py")
        != report["installed_source_sha256"]
        or not report["capture_matches_native"]
        or not report.get("capture_matches_native_bytes", False)
    ):
        raise ValueError("native/input/installed-source identity check failed")
    stored = baseline(capture)
    expected = (
        1,
        3,
        source_settings["frames"],
        source_settings["height"],
        source_settings["width"],
    )
    if stored["native_output"].shape != expected:
        raise ValueError("native full-decoder output shape differs from requested clip")
    output = Path(output)
    output.mkdir(exist_ok=False, parents=True)
    result = dict(
        schema=1,
        status="running",
        scope=__doc__,
        experiments=dict(
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            dirty=False,
        ),
        source_sha256={name: digest(ROOT / "scripts" / name) for name in SOURCES},
        capture_report_sha256=digest(capture.directory / "report.json"),
        parent_report_sha256=(
            digest(capture.parent / "report.json")
            if capture.parent is not None
            else None
        ),
        calls=[],
        limitations=[
            "No Torch/model execution: source identities, arrays, geometry and local convolution consistency are checked.",
            "Preprocessing/native encode/decode are inherited; this does not independently reconstruct those graphs.",
            "Native numerical envelope assumes finite FP32 products/accumulation with at most4K+8roundings and declared output rounding.",
            "FP64 reference rounding is included; this conservative envelope is not bit-exact hardware-arithmetic certification.",
            "Only sampled complete regions are checked numerically; tails, whole-task quality and target energy are outside scope.",
        ],
    )
    macs = values = 0
    for index in range(len(report["calls"])):
        row, data = call(capture, index)
        macs += geometry_check(row, data)
        checks = {}
        if data:
            if row["samples"] != min(
                source_settings["samples_per_call"], row["complete_regions"]
            ):
                raise ValueError(
                    "sample count differs from declared sampling configuration"
                )
            checks = reference_check(row, data)
            values += checks["reference_values"]
        result["calls"].append(dict(index=index, layer=row["layer"], **checks))
        (output / "report.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        print(index, "PASS", checks.get("reference_values", 0), flush=True)
    if (
        macs != report["native_dense_macs"]
        or sum(bool(row["samples"]) for row in report["calls"])
        != report["sampled_calls"]
    ):
        raise ValueError(
            "capture aggregate counts disagree with executed call geometry"
        )
    result.update(
        status="complete", native_dense_macs=macs, local_reference_values=values
    )
    (output / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("COMPLETE", len(result["calls"]), values, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.capture, args.parent, args.output)


if __name__ == "__main__":
    main()
