#!/usr/bin/env python3
"""Independently audit header-certified full-video recoding and exact lowering."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from archive_selective_reference_evidence import attachment_paths
from report_headroom_temporal import documents, validate_reference, verify_source
from report_wan_temporal import video_images
from report_winograd import audit_fields, scalar_metrics, write_table


def audit_calls(report, case, capture):
    settings = report["settings"]
    spread = settings["common_scale_spread"]
    boundary = settings.get("common_scale_boundary", "containing")
    suffix = "-nearest" if boundary == "nearest" else ""
    if (spread not in (0, 1, 2) or boundary not in ("containing", "nearest")
            or settings["headroom_minimum"] is not None or not settings["zero_aware"]
            or case["case"] != f"common{spread}{suffix}-w{settings['weight_bits']}"):
        raise ValueError("unsupported common-scale precision policy")
    originals = [row for row in capture["calls"] if row["temporal_candidate"]]
    if len(originals) != len(case["calls"]):
        raise ValueError("full native call scope required")
    for row, original in zip(case["calls"], originals):
        if any(row[key] != original[key] for key in ("layer", "input_shape", "cache_shape", "output_shape")):
            raise ValueError("native geometry changed")
        batch, channels, _, _, _ = original["input_shape"]
        _, outputs, time, height, width = original["output_shape"]
        groups = batch * height * width * math.ceil(9 * channels / 256)
        windows = math.ceil(outputs / 128)
        headers = 4 * (time // 2) * groups
        all_groups = math.ceil(time / 2) * groups * windows
        counts = row["selected_precision_row_k_n_groups"]
        selected = counts["common7-fast"]
        fast, direct = row["fast_rows_k_n_groups"], row["direct_rows_k_n_groups"]
        if (row["K"] != 256 or row["N"] != 128 or row["activation_bits"] != 8
                or row["common_scale_spread"] != spread
                or row.get("common_scale_boundary", "containing") != boundary
                or row["force_direct"] != settings["force_direct"]
                or row["reference_zero_products_not_elided"]
                or row["activation_groups_observed"] != headers + 3 * (time % 2) * groups
                or row["source_header_groups_reduced"] != headers
                or row["source_values_recoded"] != headers * 256
                or set(counts) != {"8-direct", "common7-fast"}
                or sum(counts.values()) != all_groups or min(counts.values()) < 0
                or not 0 <= selected <= time // 2 * groups * windows
                or fast + direct != all_groups
                or fast != (0 if settings["force_direct"] else selected)
                or not 0 <= row["integer_partial_vectors"] <= 3 * time * groups * windows):
            raise ValueError("header reuse, source precision or product-count contract changed")


def generate(archives, baseline_archive, output):
    baseline = documents(baseline_archive)
    capture_name, capture_entry, capture = next(row for row in baseline
                                               if row[2]["kind"] == "wan-real-video-causal-capture")
    root = Path(__file__).resolve().parents[1]
    verify_source(capture, root)
    attachments = attachment_paths(baseline_archive)
    native_path = attachments[f"{capture_name}/baseline.npz"]
    if hashlib.sha256(native_path.read_bytes()).hexdigest() != capture["baseline"]["sha256"]:
        raise ValueError("native arrays changed")
    with np.load(native_path, allow_pickle=False) as data:
        native = data["raw"].copy()
    rows, arrays, provenance = [], {}, []
    for archive in archives:
        current = documents(archive)
        extra = attachment_paths(archive)
        if attachments.keys() & extra.keys():
            raise ValueError("overlapping logical campaign attachments")
        attachments.update(extra)
        for campaign, _, report in current:
            if report["kind"] != "wan-header-common-scale-decoder":
                raise ValueError("common-scale replay archive required")
            validate_reference(report, capture, capture_entry)
            commit = verify_source(report, root)
            provenance.append({"campaign": campaign, "source_commit": commit})
            for case in report["cases"]:
                if case["status"] != "complete":
                    raise ValueError("complete full-video output required")
                audit_calls(report, case, capture)
                key = (case["case"], report["settings"]["force_direct"])
                if key in arrays:
                    raise ValueError("duplicate recoding case")
                path = attachments[case["arrays"].removeprefix("results/")]
                if hashlib.sha256(path.read_bytes()).hexdigest() != case["arrays_sha256"]:
                    raise ValueError("full-video output changed")
                arrays[key] = path
                with np.load(path, allow_pickle=False) as data:
                    if not np.array_equal(video_images(data["raw"]), data["images"]):
                        raise ValueError("BF16 image conversion changed")
                    audit_fields(scalar_metrics(data["raw"], native), case["raw_vs_original"])
                    audit_fields(scalar_metrics(data["images"], video_images(native)), case["image_vs_original"])
                row = {"campaign": campaign, "case": key[0], "force_direct": key[1],
                       **case["image_vs_original"]}
                for field in ("integer_partial_vectors", "activation_groups_observed",
                              "source_header_groups_reduced", "source_values_recoded"):
                    row[field] = sum(call[field] for call in case["calls"])
                rows.append(row)
    contrasts = []
    for (label, direct), path in arrays.items():
        if not direct:
            continue
        with np.load(arrays[label, False], allow_pickle=False) as a, np.load(path, allow_pickle=False) as b:
            for key in ("raw", "images"):
                if a[key].dtype != b[key].dtype or a[key].tobytes() != b[key].tobytes():
                    raise ValueError("lowering changed selected-code full-video output")
                contrasts.append({"case": label, "array": key, "bit_identical": True,
                                  **scalar_metrics(a[key], b[key])})
    if not contrasts:
        raise ValueError("at least one matched direct control required")
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "cases.csv", rows)
    write_table(output / "contrasts.csv", contrasts)
    summary = {"campaigns": len(provenance), "cases": len(rows), "exact_array_contrasts": len(contrasts),
               "provenance": provenance, "limitations": [
                   "Audits preserved full outputs and counters; not every intermediate header/decision is regenerated",
                   "Reference reduces magnitude headers and recodes all paired values once before N reuse",
                   "Source-envelope bounds do not certify task quality or target-chip energy",
               ]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, action="append", required=True)
    parser.add_argument("--baseline-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.archive, args.baseline_archive, args.output)


if __name__ == "__main__":
    main()
