#!/usr/bin/env python3
"""Verify live precision/path fidelity against uniform and causal-shape controls."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from archive_selective_reference_evidence import attachment_paths, verify_all
from report_wan_temporal import video_images, audit_calls as audit_uniform_calls
from report_winograd import audit_fields, scalar_metrics, write_table


def audit_calls(report, case, capture):
    settings = report["settings"]
    minimum = settings.get("headroom_minimum")
    policy = settings.get("headroom_policy", "dynamic")
    paired_bits = 8 if minimum is not None else int(case["case"].split("-")[0][1:])
    expected = [row for row in capture["calls"] if row["temporal_candidate"]]
    if len(case["calls"]) != len(expected):
        raise ValueError("full native convolution scope required")
    for row, original in zip(case["calls"], expected):
        if any(row[key] != original[key] for key in ("layer", "input_shape", "cache_shape", "output_shape")):
            raise ValueError("native graph geometry changed")
        batch, channels, _, _, _ = row["input_shape"]
        _, outputs, time, height, width = row["output_shape"]
        groups = batch * height * width * math.ceil(9 * channels / 256)
        windows = math.ceil(outputs / 128)
        all_groups = math.ceil(time / 2) * groups * windows
        fast, direct = row["fast_rows_k_n_groups"], row["direct_rows_k_n_groups"]
        candidates = 9 - minimum if minimum is not None else 1
        observed = groups * (4 * (time // 2) * candidates + 3 * (time % 2))
        if (row["K"] != 256 or row["N"] != 128 or row["activation_bits"] != paired_bits
                or not settings["zero_aware"] or row["reference_zero_products_not_elided"]
                or row["force_direct"] != settings["force_direct"]
                or row["activation_groups_observed"] != observed
                or fast + direct != all_groups or min(fast, direct) < 0
                or fast > time // 2 * groups * windows
                or not 0 <= row["integer_partial_vectors"] <= 3 * time * groups * windows):
            raise ValueError("candidate work or precision contract mismatch")
        if minimum is not None:
            counts = row["selected_precision_row_k_n_groups"]
            if (row["adaptive_minimum_bits"] != minimum or sum(counts.values()) != all_groups
                    or any(value < 0 for value in counts.values())
                    or (minimum == 7 and counts["6-fast"])
                    or (time == 1 and counts["8-direct"] != all_groups)
                    or (settings["force_direct"] and fast)
                    or (policy == "dynamic" and not settings["force_direct"]
                        and fast != all_groups - counts["8-direct"])
                    or (policy == "weights-only"
                        and (counts.get(f"{minimum}-static", 0) + counts["8-direct"] != all_groups
                             or fast > counts.get(f"{minimum}-static", 0)))):
                raise ValueError("selected source precision coverage mismatch")
        elif row["singleton_bits"] != settings["singleton_bits"]:
            raise ValueError("shape-only singleton precision mismatch")


def documents(archive):
    verify_all(archive)
    index = json.loads((archive / "index.json").read_text())
    return [(Path(entry["source"]).parts[0], entry,
             json.loads(gzip.decompress((archive / entry["archive"]).read_bytes())))
            for entry in index["files"]]


def validate_reference(report, capture, capture_entry):
    if (report["capture_sha256"] != capture_entry["source_sha256"]
            or report["checkpoint"] != capture["checkpoint"]
            or report["baseline_sha256"] != capture["baseline"]["sha256"]
            or not report["native_matches_capture"]):
        raise ValueError("unmatched native video reference")


def verify_source(report, root):
    if report["status"] != "complete" or report["experiments"]["dirty"]:
        raise ValueError("complete clean-source campaign required")
    commit = report["experiments"]["commit"]
    for name, sha in report["source_sha256"].items():
        source = subprocess.check_output(["git", "show", f"{commit}:scripts/{name}"], cwd=root)
        if hashlib.sha256(source).hexdigest() != sha:
            raise ValueError("declared numerical source changed")
    return commit


def generate(archive, baseline_archive: Path, output: Path):
    archives = [archive] if isinstance(archive, Path) else archive
    base = documents(baseline_archive)
    current = [document for path in archives for document in documents(path)]
    attachments = attachment_paths(baseline_archive)
    for path in archives:
        additional = attachment_paths(path)
        if attachments.keys() & additional.keys():
            raise ValueError("overlapping logical campaign attachments")
        attachments.update(additional)
    capture_name, capture_entry, capture = next(row for row in base if row[2]["kind"] == "wan-real-video-causal-capture")
    baseline_path = attachments[f"{capture_name}/baseline.npz"]
    if hashlib.sha256(baseline_path.read_bytes()).hexdigest() != capture["baseline"]["sha256"]:
        raise ValueError("native baseline container changed")
    with np.load(baseline_path, allow_pickle=False) as data:
        native = data["raw"].copy()
    root = Path(__file__).resolve().parents[1]
    cases, arrays, provenance = [], {}, []
    for campaign, _, report in current:
        validate_reference(report, capture, capture_entry)
        commit = verify_source(report, root)
        provenance.append({"campaign": campaign, "source_commit": commit})
        for case in report["cases"]:
            if case["status"] != "complete":
                raise ValueError("incomplete full-video case")
            audit_calls(report, case, capture)
            key = (case["case"], report["settings"]["force_direct"])
            if key in arrays:
                raise ValueError("duplicate precision policy/control")
            path = attachments[case["arrays"].removeprefix("results/")]
            if hashlib.sha256(path.read_bytes()).hexdigest() != case["arrays_sha256"]:
                raise ValueError("full-video output container changed")
            arrays[key] = path
            with np.load(path, allow_pickle=False) as data:
                if data["raw"].shape != native.shape or not np.isfinite(data["raw"]).all():
                    raise ValueError("invalid full-video output")
                if not np.array_equal(video_images(data["raw"]), data["images"]):
                    raise ValueError("BF16 video conversion differs")
                audit_fields(scalar_metrics(data["raw"], native), case["raw_vs_original"])
                audit_fields(scalar_metrics(data["images"], video_images(native)), case["image_vs_original"])
            cases.append({"campaign": campaign, "case": case["case"], "force_direct": key[1],
                          **case["image_vs_original"],
                          "integer_partial_vectors": sum(row["integer_partial_vectors"] for row in case["calls"]),
                          "reference_candidate_groups": sum(row["activation_groups_observed"] for row in case["calls"])})
    contrasts = []
    for label in ("auto7-w7", "auto6-w7"):
        if (label, False) not in arrays or (label, True) not in arrays:
            raise ValueError("matched selected-direct controls required")
        with np.load(arrays[label, False], allow_pickle=False) as a, np.load(arrays[label, True], allow_pickle=False) as b:
            for key in ("raw", "images"):
                bit_equal = a[key].dtype == b[key].dtype and a[key].tobytes() == b[key].tobytes()
                if not bit_equal:
                    raise ValueError("fast lowering changed selected-precision full-video output")
                contrasts.append({"case": label, "array": key, "bit_identical": bit_equal,
                                  **scalar_metrics(a[key], b[key])})
    uniform = {}
    for campaign, _, report in base:
        verify_source(report, root)
        if report["kind"] == "wan-temporal-integer-decoder" and report["settings"].get("zero_aware"):
            validate_reference(report, capture, capture_entry)
            for case in report["cases"]:
                if case["status"] != "complete":
                    raise ValueError("complete uniform comparator required")
                audit_uniform_calls(report, case, capture)
                path = attachments[case["arrays"].removeprefix("results/")]
                if hashlib.sha256(path.read_bytes()).hexdigest() != case["arrays_sha256"]:
                    raise ValueError("uniform full-video output container changed")
                with np.load(path, allow_pickle=False) as data:
                    if not np.array_equal(video_images(data["raw"]), data["images"]):
                        raise ValueError("uniform image conversion differs")
                    audit_fields(scalar_metrics(data["raw"], native), case["raw_vs_original"])
                    audit_fields(scalar_metrics(data["images"], video_images(native)), case["image_vs_original"])
                uniform[case["case"], report["settings"]["force_direct"]] = path
                if not report["settings"]["force_direct"] or case["case"] == "a8-w7":
                    cases.append({"campaign": campaign, "case": case["case"],
                                  "force_direct": report["settings"]["force_direct"],
                                  **case["image_vs_original"],
                                  "integer_partial_vectors": sum(row["integer_partial_vectors"] for row in case["calls"])})
    with np.load(uniform["a8-w7", False], allow_pickle=False) as a, np.load(uniform["a8-w7", True], allow_pickle=False) as b:
        for key in ("raw", "images"):
            bit_equal = a[key].dtype == b[key].dtype and a[key].tobytes() == b[key].tobytes()
            if not bit_equal:
                raise ValueError("uniform INT8 fast path changed full-video output")
            contrasts.append({"case": "a8-w7", "array": key, "bit_identical": True,
                              **scalar_metrics(a[key], b[key])})
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "cases.csv", cases)
    write_table(output / "contrasts.csv", contrasts)
    summary = {"campaigns": len(current), "comparison_cases": len(cases),
               "exact_array_contrasts": len(contrasts), "provenance": provenance,
               "limitations": ["Current and uniform output metrics, sources and geometry are independently recalculated",
                               "Selected-direct controls force products after the same lossy precision decisions",
                               "Counts do not regenerate each live guard, price memory/queues, or prove task quality",
                               "Reference may repeat maxima and source guards; candidate counters are not an optimized hardware schedule"]}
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
