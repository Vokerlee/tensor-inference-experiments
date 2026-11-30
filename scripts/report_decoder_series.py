#!/usr/bin/env python3
"""Audit completed decoder outputs without relabeling interrupted campaigns."""

import argparse
import gzip
import json
from pathlib import Path

from archive_selective_reference_evidence import attachment_paths, verify_all
from report_winograd import decoder_rows, transfer_rows, write_table


def generate(archive: Path, output: Path, allowed_incomplete: set[str]) -> dict:
    verify_all(archive)
    attachments = attachment_paths(archive)
    index = json.loads((archive / "index.json").read_text())
    cases, inputs, calls, transfers, sources = [], [], [], [], []
    reference = None
    seen = set()
    for entry in index["files"]:
        report = json.loads(gzip.decompress((archive / entry["archive"]).read_bytes()))
        campaign = Path(entry["source"]).parts[0]
        if campaign in seen:
            raise ValueError("duplicate campaign")
        seen.add(campaign)
        if report["status"] != "complete" and campaign not in allowed_incomplete:
            raise ValueError("incomplete campaign requires explicit acknowledgment")
        if report["experiments"]["dirty"]:
            raise ValueError("clean numerical source required")
        if any(call.get("source_codec") == "producer-grid"
               for case in report["cases"] for call in case["calls"]):
            raise ValueError("producer-grid transfers need their own representation ledger")
        rows, per_input, layer_calls = decoder_rows(report, campaign, attachments)
        original = next(row for row in rows if row["case"] == "original")
        identity = (original["capture_sha256"], original["inputs"],
                    original["minimum_outputs"], original["raw_output_sha256"])
        if reference is not None and reference != identity:
            raise ValueError("series must share capture, scope and exact unchanged reference")
        reference = identity
        cases.extend(rows)
        inputs.extend(per_input)
        calls.extend(layer_calls)
        transfers.extend(transfer_rows(report, campaign))
        sources.append({"campaign": campaign, "recorded_status": report["status"],
                        "source": report["experiments"], "payload_sha256": entry["payload_sha256"],
                        "available_completed_cases": [row["case"] for row in rows]})
    if not allowed_incomplete <= seen:
        raise ValueError("acknowledgment names an absent campaign")
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("cases", cases), ("inputs", inputs), ("calls", calls), ("transfers", transfers)):
        write_table(output / f"{name}.csv", rows)
    summary = {"schema": 1, "sources": sources, "audited_containers": len(cases),
               "per_input_audits": len(inputs), "layer_calls": len(calls),
               "shared_reference_identical": True,
               "limitations": ["Incomplete campaigns retain their original status",
                               "Only cases with preserved complete arrays are included",
                               "Repeated captures are not independent new inputs",
                               "Pixel fidelity and conditional transfers are not task quality or energy"]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-incomplete", action="append", default=[])
    args = parser.parse_args()
    print(json.dumps(generate(args.archive, args.output, set(args.allow_incomplete)), indent=2))


if __name__ == "__main__":
    main()
