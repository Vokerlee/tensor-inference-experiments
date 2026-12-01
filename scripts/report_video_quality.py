#!/usr/bin/env python3
"""Recalculate original-RGB fidelity from preserved video experiment arrays."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from archive_selective_reference_evidence import attachment_paths, verify_all
from report_wan_temporal import video_images
from report_winograd import write_table
from video_quality import quality


def generate(archives, output: Path):
    documents, attachments = [], {}
    provenance = []
    for path in archives:
        verify_all(path)
        current = attachment_paths(path)
        if attachments.keys() & current.keys():
            raise ValueError("overlapping logical campaign attachments")
        attachments.update(current)
        index = json.loads((path / "index.json").read_text())
        documents.extend((Path(row["source"]).parts[0],
                          json.loads(gzip.decompress((path / row["archive"]).read_bytes())))
                         for row in index["files"])
        provenance.append({"archive": path.name,
                           "index_sha256": hashlib.sha256((path / "index.json").read_bytes()).hexdigest()})
    captures = [(name, d) for name, d in documents if d["kind"] == "wan-real-video-causal-capture"]
    if len(captures) != 1:
        raise ValueError("one native video capture required per quality table")
    name, capture = captures[0]
    baseline = attachments[f"{name}/baseline.npz"]
    if hashlib.sha256(baseline.read_bytes()).hexdigest() != capture["baseline"]["sha256"]:
        raise ValueError("native reference container changed")
    with np.load(baseline, allow_pickle=False) as data:
        pixels, native = data["pixels"].copy(), video_images(data["raw"])
    rows = [{"campaign": name, "case": "native", "metrics": quality(native, pixels, native)}]
    inputs = []

    def per_frame(campaign, label, values):
        for index in range(values.shape[1]):
            result = quality(values[:, index:index + 1], pixels[index:index + 1], native[:, index:index + 1])
            inputs.append({"campaign": campaign, "case": label, "frame_index": index,
                           "psnr_vs_input": result["vs_input"]["psnr_unit_range"],
                           "psnr_vs_native": result["vs_native"]["psnr_unit_range"]})

    per_frame(name, "native", native)
    for campaign, report in documents:
        if "cases" not in report:
            continue
        if report["status"] != "complete" or report["settings"]["force_direct"]:
            continue
        if not report["settings"].get("zero_aware", False):
            continue
        if report["checkpoint"] != capture["checkpoint"]:
            raise ValueError("quality cases use another checkpoint")
        for case in report["cases"]:
            if case["status"] != "complete":
                raise ValueError("complete full-video output required")
            path = attachments[case["arrays"].removeprefix("results/")]
            if hashlib.sha256(path.read_bytes()).hexdigest() != case["arrays_sha256"]:
                raise ValueError("video output container changed")
            with np.load(path, allow_pickle=False) as data:
                if not np.array_equal(video_images(data["raw"]), data["images"]):
                    raise ValueError("preserved image conversion differs")
                result = quality(data["images"], pixels, native)
                rows.append({"campaign": campaign, "case": case["case"], "metrics": result})
                per_frame(campaign, case["case"], data["images"])
    table = [{"campaign": row["campaign"], "case": row["case"],
              "psnr_vs_input": row["metrics"]["vs_input"]["psnr_unit_range"],
              "psnr_vs_native": row["metrics"]["vs_native"]["psnr_unit_range"],
              "temporal_delta_rmse_vs_native": (row["metrics"]["temporal_delta_vs_native"] or {}).get("rmse")}
             for row in rows]
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "quality.csv", table)
    write_table(output / "frames.csv", inputs)
    summary = {"cases": rows, "archive_provenance": provenance, "limitations": [
        "Original uint8 RGB is divided by255 in FP64; decoder output follows recorded BF16 denormalization",
        "Temporal first-difference error is a numerical diagnostic, not a perceptual flicker score",
        "Reconstruction PSNR is distinct from generation FID/CLIP, semantic utility or device energy",
        "This rechecks array fidelity, not every source-policy decision or the prior hardware work audit",
    ]}
    (output / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("verified", len(rows), "complete-video quality rows and", len(inputs), "per-frame rows")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.archive, args.output)


if __name__ == "__main__":
    main()
