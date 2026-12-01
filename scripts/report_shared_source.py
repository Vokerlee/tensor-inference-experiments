#!/usr/bin/env python3
"""Audit shared-source decoder arrays, image conversion and logical byte counts."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from archive_selective_reference_evidence import attachment_paths, verify_all
from report_winograd import audit_fields, scalar_metrics, write_table
from replicated_winograd_models import NUMERICAL_SOURCES


SOURCES = (
    "sana_shared_source_pilot.py", "shared_source_quantization.py", "winograd_input_encoding.py",
    "sana_resize_pilot.py", "sana_decoder_feedback.py", "activation_pilot.py", "modern_models.py",
)


def round_bf16(values):
    """Independent finite FP32-to-BF16 nearest-even conversion, returned as FP32."""
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("finite BF16 image conversion required")
    words = values.view(np.uint32)
    rounded = (words + np.uint32(0x7fff) + ((words >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(np.float32)


def image_conversion(raw):
    """Match the two BF16 arithmetic operations before clamping and NHWC layout."""
    scaled = round_bf16(round_bf16(raw) * np.float32(0.5))
    return np.clip(round_bf16(scaled + np.float32(0.5)), 0, 1).transpose(0, 2, 3, 1)


def audit_call(call, bits):
    shape = call["input_shape"]
    if len(shape) != 4 or any(not isinstance(size, int) or size < 1 for size in shape):
        raise ValueError("positive NCHW dimensions required")
    batch, channels, height, width = shape
    padded_channels = math.ceil(channels / 32) * 32
    values = math.prod(shape)
    padded = batch * padded_channels * height * width
    groups = padded // 32
    expected = {
        "source_group": 32, "source_values": values,
        "padded_values": padded, "observer_groups": groups,
        "scale_bytes_assuming_int16": 2 * groups, "bf16_source_bytes": 2 * values,
    }
    if bits == "auto":
        low, high = call["int4_groups"], call["int8_groups"]
        if (type(low) is not int or type(high) is not int or min(low, high) < 0 or low + high != groups
                or call["policy"] != "source-l1-4-or-8" or not 1 <= call["threshold_shift"] <= 8):
            raise ValueError("invalid mixed source groups or gate")
        expected.update(logical_packed_code_bytes=16 * low + 32 * high,
                        mode_bitmap_bytes=(groups + 7) // 8, int4_groups=low, int8_groups=high,
                        candidate_int4_values=padded, conditional_int8_reencode_values=32 * high,
                        reference_computes_both_candidates_values=2 * padded)
    else:
        expected.update(source_bits=bits, logical_packed_code_bytes=(padded * bits + 7) // 8)
    for key, value in expected.items():
        if call[key] != value:
            raise ValueError(f"incorrect source ledger field: {key}")
    if not 0 <= call["zero_groups"] <= groups or not 0 <= call["source_changed_values"] <= values:
        raise ValueError("source counts outside their domain")
    if not call["error_statistics_are_evaluation_only"]:
        raise ValueError("diagnostic error statistics cannot be labelled hardware costs")
    return expected


def audit_convolution(call, mode):
    batch, channels, height, width = call["input_shape"]
    outputs = call["output_shape"][1]
    rows = batch * math.ceil(height / 2) * math.ceil(width / 2)
    dense = 16 * rows * math.ceil(channels / 256) * math.ceil(outputs / 128)
    if (call["K"] != 256 or call["N"] != 128 or call["mode"] != mode
            or call["output_shape"] != [batch, outputs, height, width]
            or call["dense_partial_vectors"] != dense
            or call["integer_partial_vectors"] + call["elided_partial_vectors"] != dense
            or call["full_f2_input_transform_planes"] != 16):
        raise ValueError("inconsistent physical F2 convolution ledger")
    issued = call["integer_partial_vectors"]
    if (not 9 * dense <= 16 * issued <= 16 * dense
            or (mode == "off" and issued != dense)
            or (mode == "on" and 16 * issued != 9 * dense)):
        raise ValueError("incorrect elided F2 partial-vector count")
    return issued, dense


def audit_report(report, attachments, capture):
    if report["status"] != "complete" or report["kind"] != "shared-block-source":
        raise ValueError("complete shared-block-source report required")
    count = report["count"]
    if count < 1 or len(capture) != count or len(set(report["blocks"])) != len(report["blocks"]):
        raise ValueError("invalid input count or repeated block names")
    cases = report["cases"]
    labels = [case["case"] for case in cases]
    if not labels or labels[0] != "original" or len(set(labels)) != len(labels):
        raise ValueError("unique cases with original first required")
    reference = None
    case_rows, input_rows, calls = [], [], []
    for case in cases:
        if case["status"] != "complete" or [row["index"] for row in case["per_input"]] != list(range(count)):
            raise ValueError("incomplete or misordered per-input outputs")
        outputs = {"raw": [], "images": []}
        for row in case["per_input"]:
            path = attachments[row["arrays"].removeprefix("results/")]
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["arrays_sha256"]:
                raise ValueError("per-input array hash disagrees with report")
            with np.load(path, allow_pickle=False) as arrays:
                raw, images = arrays["raw"], arrays["images"]
                if raw.shape != capture[row["index"]:row["index"] + 1].shape:
                    raise ValueError("output shape differs from capture")
                if not np.isfinite(raw).all() or not np.array_equal(image_conversion(raw), images):
                    raise ValueError("saved image conversion differs from BF16 decoder output")
                outputs["raw"].append(raw.copy())
                outputs["images"].append(images.copy())
        outputs = {key: np.concatenate(values) for key, values in outputs.items()}
        bits = case["bits"]
        if case["case"] == "original":
            if bits is not None or case["calls"] or not np.array_equal(outputs["raw"], capture):
                raise ValueError("native reference differs from captured decoder output")
            reference = outputs
        elif bits not in (4, 8, "auto"):
            raise ValueError("fixed INT4/INT8 or explicit auto case required")
        if reference is None:
            raise ValueError("native reference missing")
        image_metrics = None
        for array, key in (("raw", "raw_vs_original"), ("images", "image_vs_original")):
            calculated = scalar_metrics(outputs[array], reference[array])
            audit_fields(calculated, case[key])
            if array == "images":
                image_metrics = calculated
            for index, row in enumerate(case["per_input"]):
                actual = scalar_metrics(outputs[array][index], reference[array][index])
                audit_fields(actual, row[key])
                input_rows.append({"case": case["case"], "input_index": index, "array": array, **actual})
        required = {(index, layer) for index in range(count) for layer in report["blocks"]}
        seen = set()
        totals = {key: 0 for key in ("logical_packed_code_bytes", "scale_bytes_assuming_int16",
                                     "bf16_source_bytes", "observer_groups", "source_values",
                                     "mode_bitmap_bytes", "int4_groups", "int8_groups",
                                     "candidate_int4_values", "conditional_int8_reencode_values")}
        for call in case["calls"]:
            identity = (call["input_index"], call["layer"])
            if identity not in required or identity in seen:
                raise ValueError("missing, duplicate or unexpected shared-reader call")
            seen.add(identity)
            fields = audit_call(call, bits)
            if bits == "auto" and call["threshold_shift"] != case["threshold_shift"]:
                raise ValueError("per-call gate differs from case policy")
            for key in totals:
                totals[key] += fields.get(key, 0)
            calls.append({"case": case["case"], **call})
        if bits is not None and seen != required:
            raise ValueError("not every selected block was quantized for every input")
        convolution_calls = case.get("convolution_calls", [])
        f2_mode = case.get("f2_mode")
        actual_vectors = dense_vectors = 0
        seen_convolutions = set()
        for call in convolution_calls:
            identity = (call["input_index"], call["layer"])
            if identity not in required or identity in seen_convolutions:
                raise ValueError("duplicate or unexpected convolution call")
            seen_convolutions.add(identity)
            issued, dense = audit_convolution(call, f2_mode)
            actual_vectors += issued
            dense_vectors += dense
        if (f2_mode is not None and seen_convolutions != required) or (f2_mode is None and convolution_calls):
            raise ValueError("incomplete or unexpected convolution coverage")
        total_bytes = sum(totals[key] for key in (
            "logical_packed_code_bytes", "scale_bytes_assuming_int16", "mode_bitmap_bytes"))
        baseline = totals["bf16_source_bytes"]
        case_rows.append({"case": case["case"], "inputs": count, "block_calls": len(seen),
                          **image_metrics, **totals, "logical_total_bytes": total_bytes,
                          "f2_mode": f2_mode, "integer_partial_vectors": actual_vectors,
                          "dense_partial_vectors": dense_vectors,
                          "logical_fraction_of_bf16": total_bytes / baseline if baseline else None})
    return case_rows, input_rows, calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_all(args.archive)
    index = json.loads((args.archive / "index.json").read_text())
    if len(index["files"]) != 1:
        raise ValueError("one decoder report required")
    report = json.loads(gzip.decompress((args.archive / index["files"][0]["archive"]).read_bytes()))
    expected_sources = (*SOURCES, "adaptive_source_quantization.py") if report["schema"] >= 2 else SOURCES
    if report["schema"] == 3:
        expected_sources = (*expected_sources, *NUMERICAL_SOURCES)
    if set(report["source_sha256"]) != set(expected_sources):
        raise ValueError("incomplete declared source fingerprint")
    repo = Path(__file__).resolve().parents[1]
    commit = report["experiments"]["commit"]
    for name in expected_sources:
        data = subprocess.check_output(["git", "show", f"{commit}:scripts/{name}"], cwd=repo)
        if hashlib.sha256(data).hexdigest() != report["source_sha256"][name]:
            raise ValueError(f"source hash differs from recorded commit: {name}")
    attachments = attachment_paths(args.archive)
    capture_paths = [path for path in attachments.values()
                     if hashlib.sha256(path.read_bytes()).hexdigest() == report["input_sha256"]]
    if len(capture_paths) != 1:
        raise ValueError("one byte-exact captured input container required")
    with np.load(capture_paths[0], allow_pickle=False) as arrays:
        capture = arrays["raw"][:report["count"]].copy()
    cases, inputs, calls = audit_report(report, attachments, capture)
    args.output.mkdir(parents=True, exist_ok=False)
    write_table(args.output / "cases.csv", cases)
    write_table(args.output / "inputs.csv", inputs)
    (args.output / "calls.json").write_text(json.dumps(calls, indent=2) + "\n")
    summary = {
        "source_commit": commit, "declared_source_files_verified": len(expected_sources),
        "cases": len(cases), "per_input_containers": len(inputs) // 2, "block_calls": len(calls),
        "limitations": ["Source error and zero counts are recorded diagnostics; source operands were not archived",
                        "Byte counts describe a hypothetical packed representation, not measured physical traffic",
                        "Model pixel fidelity is not task quality, hardware timing or energy",
                        "Source hash verification covers the declared files, not all transitive dependencies"],
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
