#!/usr/bin/env python3
"""Recalculate matched late/encoded video outputs and independent source ledgers."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from archive_selective_reference_evidence import attachment_paths
from report_headroom_temporal import documents, validate_reference, verify_source
from report_wan_temporal import video_images
from report_winograd import audit_fields, scalar_metrics, write_table
from temporal_source_ledger import audit_case


def load_archives(paths):
    attachments, reports, provenance = {}, [], []
    for path in dict.fromkeys(path.resolve() for path in paths):
        reports.extend(documents(path))
        extra = attachment_paths(path)
        if attachments.keys() & extra.keys():
            raise ValueError("overlapping logical campaign attachments")
        attachments.update(extra)
        provenance.append({"archive": path.name,
                           "index_sha256": hashlib.sha256((path / "index.json").read_bytes()).hexdigest()})
    return reports, attachments, provenance


def case_arrays(case, attachments, native):
    if case["status"] != "complete":
        raise ValueError("complete full-video case required")
    path = attachments[case["arrays"].removeprefix("results/")]
    if hashlib.sha256(path.read_bytes()).hexdigest() != case["arrays_sha256"]:
        raise ValueError("full-video output container changed")
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in ("raw", "images")}
    if arrays["raw"].shape != native.shape or not np.isfinite(arrays["raw"]).all():
        raise ValueError("invalid full-video output")
    if not np.array_equal(video_images(arrays["raw"]), arrays["images"]):
        raise ValueError("BF16 image conversion changed")
    audit_fields(scalar_metrics(arrays["raw"], native), case["raw_vs_original"])
    audit_fields(scalar_metrics(arrays["images"], video_images(native)), case["image_vs_original"])
    return arrays


def compare_settings(current, reference):
    defaults = {"headroom_minimum": None, "singleton_bits": None, "headroom_policy": "dynamic",
                "common_scale_spread": None, "common_scale_boundary": "containing"}
    for field in ("weight_bits", *defaults):
        if current.get(field, defaults.get(field)) != reference.get(field, defaults.get(field)):
            raise ValueError("unmatched precision/transform reference")
    if current.get("headroom_policy", "dynamic") != "dynamic":
        raise ValueError("this comparison requires the dynamic source policy")


def aggregate_counts_match(current, reference):
    fields = ("layer", "input_shape", "cache_shape", "output_shape", "integer_partial_vectors",
              "fast_rows_k_n_groups", "direct_rows_k_n_groups", "selected_precision_row_k_n_groups")
    return (len(current["calls"]) == len(reference["calls"])
            and all(a.get(field) == b.get(field) for a, b in zip(current["calls"], reference["calls"])
                    for field in fields))


def generate(archives, reference_archives, capture_archive, output):
    current, _, _ = load_archives(archives)
    references, attachments, provenance = load_archives([capture_archive, *reference_archives, *archives])
    captures = [row for row in references if row[2]["kind"] == "wan-real-video-causal-capture"]
    if len(captures) != 1:
        raise ValueError("exactly one native video capture required")
    capture_name, capture_entry, capture = captures[0]
    root = Path(__file__).resolve().parents[1]
    verify_source(capture, root)
    native_path = attachments[f"{capture_name}/baseline.npz"]
    if hashlib.sha256(native_path.read_bytes()).hexdigest() != capture["baseline"]["sha256"]:
        raise ValueError("native reference changed")
    with np.load(native_path, allow_pickle=False) as data:
        native = data["raw"].copy()
    lookup = {}
    for name, _, report in references:
        if ("cases" not in report or report["settings"].get("source_codec", "bf16") != "bf16"
                or report["settings"]["force_direct"] or not report["settings"].get("zero_aware", False)):
            continue
        for case in report["cases"]:
            key = (case["case"], report["settings"].get("k_order", "channel-major"))
            if key in lookup:
                raise ValueError("duplicate late BF16 reference")
            lookup[key] = (name, report, case)
    rows, contrasts, ledgers = [], [], []
    for campaign, _, report in current:
        settings = report["settings"]
        if settings.get("source_codec") not in ("continuation9", "cells8") or settings["force_direct"]:
            raise ValueError("encoded auto-path campaign required")
        validate_reference(report, capture, capture_entry)
        commit = verify_source(report, root)
        for case in report["cases"]:
            reference_name, reference, control = lookup[case["case"], settings.get("k_order", "channel-major")]
            validate_reference(reference, capture, capture_entry)
            verify_source(reference, root)
            compare_settings(settings, reference["settings"])
            current_ledger = audit_case(report, case, capture)
            reference_ledger = audit_case(reference, control, capture)
            a, b = case_arrays(case, attachments, native), case_arrays(control, attachments, native)
            exact = settings["source_codec"] == "continuation9"
            same_counts = aggregate_counts_match(case, control)
            for key in ("raw", "images"):
                equal = a[key].dtype == b[key].dtype and a[key].tobytes() == b[key].tobytes()
                if exact and (not equal or not same_counts):
                    raise ValueError("continuation changed full outputs or aggregate path/precision counts")
                contrasts.append({"campaign": campaign, "case": case["case"], "array": key,
                                  "bit_identical": equal, "aggregate_path_precision_counts_match": same_counts,
                                  **scalar_metrics(a[key], b[key])})
            rows.append({"campaign": campaign, "case": case["case"], "source_commit": commit,
                         "reference_campaign": reference_name, "source_codec": settings["source_codec"],
                         "source_placement": settings.get("source_placement", "window"),
                         "source_header_format": settings.get("source_header_format", "bf16"),
                         "producer_maximum_group": settings.get("producer_maximum_group", 32),
                         "k_order": settings.get("k_order", "channel-major"),
                         **case["image_vs_original"],
                         "integer_partial_vectors": sum(row["integer_partial_vectors"] for row in case["calls"]),
                         "source_values_max_observed": sum(row["source_values_max_observed"] for row in current_ledger),
                         "reference_values_max_observed": sum(row["source_values_max_observed"] for row in reference_ledger),
                         "source_payload_bytes": sum(row["source_payload_bytes"] for row in current_ledger),
                         "source_bf16_bytes_equivalent": sum(row["source_bf16_bytes_equivalent"] for row in current_ledger)})
            for call_index, ledger in enumerate(current_ledger):
                ledgers.append({"campaign": campaign, "case": case["case"], "call_index": call_index, **ledger})
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "cases.csv", rows)
    write_table(output / "contrasts.csv", contrasts)
    write_table(output / "layers.csv", ledgers)
    summary = {"campaigns": len(current), "cases": len(rows), "array_contrasts": len(contrasts),
               "archive_provenance": provenance, "limitations": [
                   "Recalculates preserved outputs and geometry ledgers; not every intermediate activation or individual controller mask is archived",
                   "Equal per-call aggregate precision/path counters are distinct from an independently checked complete decision trace",
                   "Legacy observer-value counts are derived from recorded group counts and their declared width",
                   "Producer payload is per supplied padded native-call source; window payload is a sum of lowered batches",
                   "Neither byte volume nor observer visits establishes cache traffic, buffer liveness, target cycles or energy",
               ]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, action="append", required=True)
    parser.add_argument("--reference-archive", type=Path, action="append", default=[])
    parser.add_argument("--capture-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.archive, args.reference_archive, args.capture_archive, args.output)


if __name__ == "__main__":
    main()
