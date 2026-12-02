#!/usr/bin/env python3
"""Audit complete affine decoder campaigns and matched direct/five controls."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from affine_decoder_audit import compare
from report_headroom_temporal import validate_reference, verify_source
from report_source_codec import case_arrays, load_archives
from report_winograd import write_table


def generate(
    archive,
    reference_archives,
    capture_archive,
    pairs,
    output,
    *,
    allow_engine_change=False,
):
    current, _, _ = load_archives([archive])
    reports, attachments, provenance = load_archives(
        [archive, *reference_archives, capture_archive]
    )
    captures = [
        item for item in reports if item[2]["kind"] == "wan-real-video-causal-capture"
    ]
    if len(captures) != 1:
        raise ValueError("exactly one native capture required")
    capture_name, capture_entry, capture = captures[0]
    root = Path(__file__).resolve().parents[1]
    verify_source(capture, root)
    native_path = attachments[f"{capture_name}/baseline.npz"]
    if (
        hashlib.sha256(native_path.read_bytes()).hexdigest()
        != capture["baseline"]["sha256"]
    ):
        raise ValueError("native reference changed")
    with np.load(native_path, allow_pickle=False) as arrays:
        native = arrays["raw"].copy()
    lookup = {name: report for name, _, report in reports}
    mapping = dict(pairs)
    names = {name for name, _, report in current if "cases" in report}
    if len(mapping) != len(pairs) or set(mapping) != names:
        raise ValueError("each current campaign requires exactly one explicit control")
    rows, ledgers, comparisons = [], [], []
    for name in sorted(names):
        report, reference = lookup[name], lookup[mapping[name]]
        for document in (report, reference):
            verify_source(document, root)
            validate_reference(document, capture, capture_entry)
        layers = set(report["cases"][0]["encoded_history_state"]["layers"])
        current_arrays = {
            case["case"]: case_arrays(case, attachments, native)
            for case in report["cases"]
        }
        reference_arrays = {
            case["case"]: case_arrays(case, attachments, native)
            for case in reference["cases"]
        }
        checked = compare(
            report,
            reference,
            current_arrays,
            reference_arrays,
            layers,
            capture,
            allow_engine_change=allow_engine_change,
        )
        comparisons.append(
            {"campaign": name, "reference": mapping[name], "cases": checked}
        )
        for result, case in zip(checked, report["cases"]):
            rows.append(
                {
                    "campaign": name,
                    "case": result["case"],
                    "bit_identical": True,
                    "engine_changed": result["engine_changed"],
                    "call_ledgers": result["call_ledgers"],
                    "pixel_psnr_vs_native": case["image_vs_original"][
                        "psnr_unit_range"
                    ],
                    **result["counters"],
                }
            )
            ledgers.extend(
                {"campaign": name, "case": result["case"], **row}
                for row in result["owned_state"]
            )
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "cases.csv", rows)
    write_table(output / "owned-state.csv", ledgers)
    summary = {
        "schema": 1,
        "comparisons": comparisons,
        "archive_provenance": provenance,
        "limitations": [
            "Independent source geometry, owned-state lifetime, bounded work relationships and complete output bytes",
            "Aggregate counters do not reconstruct every row-level decision or measure physical traffic",
            "Changed engine/library comparisons are explicitly identified; they do not isolate algorithm-only performance",
            "Observer, affine correction, integer conversions, routing and transformed weights are not free",
            "Pixel quality on two clips is not a generative task-quality result",
            "CUDA elapsed time is not target-chip cycles or energy",
        ],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps({"campaigns": len(rows), "owned_state_ledgers": len(ledgers)}),
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument(
        "--reference-archive", type=Path, action="append", required=True
    )
    parser.add_argument("--capture-archive", type=Path, required=True)
    parser.add_argument(
        "--pair", action="append", required=True, metavar="CURRENT=REFERENCE"
    )
    parser.add_argument("--allow-engine-change", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs = [value.split("=") for value in args.pair]
    if any(len(pair) != 2 or not all(pair) for pair in pairs):
        parser.error("explicit CURRENT=REFERENCE pairs required")
    generate(
        args.archive,
        args.reference_archive,
        args.capture_archive,
        pairs,
        args.output,
        allow_engine_change=args.allow_engine_change,
    )


if __name__ == "__main__":
    main()
