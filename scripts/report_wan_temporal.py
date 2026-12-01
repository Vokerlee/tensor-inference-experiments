#!/usr/bin/env python3
"""Audit preserved real-video fidelity, scope and exact temporal path controls."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from archive_selective_reference_evidence import attachment_paths, verify_all
from report_shared_source import image_conversion
from report_winograd import audit_fields, scalar_metrics, write_table


def video_images(raw):
    batch, channels, time, height, width = raw.shape
    frames = raw.transpose(0, 2, 1, 3, 4).reshape(batch * time, channels, height, width)
    return image_conversion(frames).reshape(batch, time, height, width, channels)


def audit_calls(report, case, capture):
    expected = [row for row in capture["calls"] if row["temporal_candidate"]]
    if len(case["calls"]) != len(expected):
        raise ValueError("full native convolution scope required")
    bits = int(case["case"].split("-")[0][1:])
    settings = report["settings"]
    if ("activation_bits" in settings and
            (bits not in settings["activation_bits"]
             or case["case"] != f"a{bits}-w{settings['weight_bits']}")):
        raise ValueError("case precision differs from declared policy")
    zero_aware = report["settings"].get("zero_aware", False)
    for row, original in zip(case["calls"], expected):
        for key in ("layer", "input_shape", "cache_shape", "output_shape"):
            if row[key] != original[key]:
                raise ValueError("modified call differs from native graph geometry")
        batch, channels, _, _, _ = row["input_shape"]
        _, outputs, time, height, width = row["output_shape"]
        groups = batch * height * width * math.ceil(9 * channels / 256)
        windows = math.ceil(outputs / 128)
        paired_groups = time // 2 * groups * windows
        all_groups = math.ceil(time / 2) * groups * windows
        dense = 3 * time * groups * windows
        fast, direct = row["fast_rows_k_n_groups"], row["direct_rows_k_n_groups"]
        if (row["K"] != 256 or row["N"] != 128 or row["activation_bits"] != bits
                or row["force_direct"] != report["settings"]["force_direct"]
                or row["reference_zero_products_not_elided"] != (not zero_aware)
                or row["activation_groups_observed"] != groups * (4 * (time // 2) + 3 * (time % 2))
                or row["paired_output_frames"] != time - time % 2
                or row["unpaired_output_frames"] != time % 2
                or not 0 <= fast <= paired_groups or fast + direct != all_groups
                or not 0 <= row["integer_partial_vectors"] <= dense
                or (report["settings"]["force_direct"] and fast)
                or (not zero_aware and row["integer_partial_vectors"] != dense - 2 * fast)):
            raise ValueError("temporal conditional work or selected policy mismatch")


def generate(archive: Path, output: Path):
    verify_all(archive)
    attachments = attachment_paths(archive)
    index = json.loads((archive / "index.json").read_text())
    documents = [(Path(row["source"]).parts[0],
                  json.loads(gzip.decompress((archive / row["archive"]).read_bytes())))
                 for row in index["files"]]
    captures = [(name, d) for name, d in documents if d["kind"] == "wan-real-video-causal-capture"]
    if len(captures) != 1:
        raise ValueError("one native video capture required")
    capture_name, capture = captures[0]
    if capture["status"] != "complete" or not capture["capture_matches_native"]:
        raise ValueError("complete native-preserving capture required")
    baseline_path = attachments[f"{capture_name}/baseline.npz"]
    if hashlib.sha256(baseline_path.read_bytes()).hexdigest() != capture["baseline"]["sha256"]:
        raise ValueError("native baseline container changed")
    with np.load(baseline_path, allow_pickle=False) as data:
        reference = data["raw"].copy()
    rows, provenance, lookup = [], [], {}
    root = Path(__file__).resolve().parents[1]
    capture_entry = next(row for row in index["files"] if row["source"] == f"{capture_name}/report.json")
    for campaign, report in documents:
        if report["status"] != "complete" or report["experiments"]["dirty"]:
            raise ValueError("complete clean-source campaigns required")
        commit = report["experiments"]["commit"]
        for name, expected in report["source_sha256"].items():
            source = subprocess.check_output(["git", "show", f"{commit}:scripts/{name}"], cwd=root)
            if hashlib.sha256(source).hexdigest() != expected:
                raise ValueError("declared numerical source changed")
        provenance.append({"campaign": campaign, "source_commit": commit,
                           "declared_scripts_verified": len(report["source_sha256"])})
        if report["kind"] != "wan-temporal-integer-decoder":
            continue
        if (report["capture_sha256"] != capture_entry["source_sha256"]
                or report["checkpoint"] != capture["checkpoint"]
                or report["baseline_sha256"] != capture["baseline"]["sha256"]
                or not report["native_matches_capture"]):
            raise ValueError("unmatched native video reference")
        zero_aware = report["settings"].get("zero_aware", False)
        mode = "direct" if report["settings"]["force_direct"] else "auto"
        expected_cases = {f"a{bits}-w{report['settings']['weight_bits']}"
                          for bits in report["settings"]["activation_bits"]}
        if {case["case"] for case in report["cases"]} != expected_cases:
            raise ValueError("incomplete declared video precision sweep")
        for case in report["cases"]:
            if case["status"] != "complete":
                raise ValueError("incomplete full-video case")
            audit_calls(report, case, capture)
            path = attachments[case["arrays"].removeprefix("results/")]
            with np.load(path, allow_pickle=False) as data:
                if data["raw"].shape != reference.shape or not np.isfinite(data["raw"]).all():
                    raise ValueError("invalid full-video output")
                if not np.array_equal(video_images(data["raw"]), data["images"]):
                    raise ValueError("video image conversion differs from BF16 semantics")
                audit_fields(scalar_metrics(data["raw"], reference), case["raw_vs_original"])
                audit_fields(scalar_metrics(data["images"], video_images(reference)), case["image_vs_original"])
            key = (zero_aware, mode, case["case"])
            if key in lookup:
                raise ValueError("duplicate video policy/control")
            lookup[key] = path
            rows.append({"campaign": campaign, "case": case["case"], "zero_aware": zero_aware,
                         "mode": mode, **case["image_vs_original"],
                         "integer_partial_vectors": sum(row["integer_partial_vectors"] for row in case["calls"]),
                         "fast_row_k_n_groups": sum(row["fast_rows_k_n_groups"] for row in case["calls"]),
                         "layer_calls": len(case["calls"])})
    contrasts = []
    for case in sorted({key[-1] for key in lookup}):
        for label, left, right in (
            ("zero_elision", (False, "auto", case), (True, "auto", case)),
            ("exact_fast_path", (True, "auto", case), (True, "direct", case)),
        ):
            if left not in lookup or right not in lookup:
                raise ValueError("missing matched full-video direct/auto control")
            with np.load(lookup[left], allow_pickle=False) as a, np.load(lookup[right], allow_pickle=False) as b:
                for key in ("raw", "images"):
                    metric = scalar_metrics(a[key], b[key])
                    bit_identical = a[key].dtype == b[key].dtype and a[key].tobytes() == b[key].tobytes()
                    if not metric["identical"] or not bit_identical:
                        raise ValueError("exact temporal path changed complete-video output")
                    contrasts.append({"contrast": label, "case": case, "array": key,
                                      "bit_identical": bit_identical, **metric})
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "cases.csv", rows)
    write_table(output / "contrasts.csv", contrasts)
    summary = {"campaigns": len(provenance), "full_video_cases": len(rows),
               "exact_array_contrasts": len(contrasts), "provenance": provenance,
               "limitations": ["Full-output equality does not price row compaction or memory scheduling",
                               "Numerical work bounds do not independently regenerate all live guard decisions",
                               "One clip and pixel fidelity do not establish generative task quality or energy"]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.archive, args.output)


if __name__ == "__main__":
    main()
