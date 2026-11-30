#!/usr/bin/env python3
"""Audit full producer-grid decoders and matched transform controls."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from activation_pilot import ROOT
from archive_selective_reference_evidence import attachment_paths, verify_all
from packed_transfer_ledger import Packet, repeated
from report_winograd import decoder_rows, scalar_metrics, write_table


NUMERICAL_FILES = (
    "producer_grid_decoder.py", "producer_grid_models.py", "producer_grid.py",
    "producer_grid_winograd.py", "producer_grid_convolution.py", "winograd_input_encoding.py",
    "integer_winograd.py", "winograd_reference.py", "winograd_streaming.py",
    "winograd_decoder_pilot.py", "sana_decoder_feedback.py", "modern_models.py", "activation_pilot.py",
)


def verify_snapshot(report: dict, commit: str) -> dict:
    """Verify the declared hashed sources without rewriting global dirty flags."""
    if set(report["source_sha256"]) != set(NUMERICAL_FILES):
        raise ValueError("incomplete declared numerical source fingerprint")
    for name in NUMERICAL_FILES:
        blob = subprocess.check_output(["git", "show", f"{commit}:scripts/{name}"], cwd=ROOT)
        if hashlib.sha256(blob).hexdigest() != report["source_sha256"][name]:
            raise ValueError(f"numerical source differs from snapshot: {name}")
    return {"reference_commit": commit, "verified_declared_files": len(NUMERICAL_FILES),
            "recorded_revision": report["experiments"],
            "scope": "declared source hashes; not a claim that the entire worktree was clean"}


def generate(archive: Path, output: Path, source_commit: str) -> dict:
    verify_all(archive)
    attachments = attachment_paths(archive)
    index = json.loads((archive / "index.json").read_text())
    output.mkdir(parents=True, exist_ok=False)
    cases, inputs, calls, transfers, provenance = [], [], [], [], []
    controls, integers = {}, []
    original_identity = None
    for entry in index["files"]:
        report = json.loads(gzip.decompress((archive / entry["archive"]).read_bytes()))
        if report["status"] != "complete":
            raise ValueError("only completed source-grid campaigns supported")
        campaign = Path(entry["source"]).parts[0]
        provenance.append({"campaign": campaign, **verify_snapshot(report, source_commit)})
        rows, per_input, layer_rows = decoder_rows(report, campaign, attachments)
        original = next(row for row in rows if row["case"] == "original")
        identity = (original["capture_sha256"], original["inputs"], original["minimum_outputs"],
                    original["raw_output_sha256"])
        if original_identity is not None and identity != original_identity:
            raise ValueError("unmatched capture/scope/reference")
        original_identity = identity
        cases.extend(rows)
        inputs.extend(per_input)
        calls.extend({"campaign": campaign, **call} for case in report["cases"] for call in case["calls"])
        settings = report["settings"]
        key = tuple(settings[name] for name in ("tile", "source_bits", "source_group", "spatial", "operand_bits"))
        key = (*key, settings.get("origin", 0))
        record = next(case for case in report["cases"] if case["case"] == "producer-grid")
        if settings["floating_control"]:
            if key in controls:
                raise ValueError("duplicate matched control")
            controls[key] = (campaign, record)
        else:
            integers.append((campaign, key, record, settings["working_bits"]))
        for call in record["calls"]:
            if call.get("source_codec") != "producer-grid":
                raise ValueError("expected unique producer-grid source representation")
            source_elements = call["source_observer_values_per_group"]
            definitions = (
                ("unique_source_grid", Packet(source_elements, call["source_bits"], 2), call["source_observer_groups"]),
                ("encoded_operands", Packet(call["K"], call["operand_bits"], 2), call["operand_groups"]),
            )
            for edge, packet, count in definitions:
                for packing in ("group-aligned", "stream"):
                    transfers.append({"campaign": campaign, "layer": call["layer"],
                                      "input_index": call["input_index"], "edge": edge,
                                      "conditional_not_measured": True,
                                      **repeated(packet, count, packing=packing)})
    contrasts = []
    for campaign, key, record, width in integers:
        if key not in controls:
            raise ValueError("missing same-source floating-transform control")
        control_campaign, control = controls[key]
        current_path = attachments[record["arrays"].removeprefix("results/")]
        control_path = attachments[control["arrays"].removeprefix("results/")]
        with np.load(current_path, allow_pickle=False) as a, np.load(control_path, allow_pickle=False) as b:
            for array in ("raw", "images"):
                contrasts.append({"campaign": campaign, "control": control_campaign,
                                  "working_bits": width, "array": array,
                                  **scalar_metrics(a[array], b[array])})
    for name, rows in (("cases", cases), ("inputs", inputs), ("transfers", transfers), ("controls", contrasts)):
        write_table(output / f"{name}.csv", rows)
    (output / "calls.json").write_text(json.dumps(calls, indent=2) + "\n")
    summary = {"schema": 1, "containers_audited": len(cases), "per_input_audits": len(inputs),
               "same_source_contrasts": len(contrasts), "provenance": provenance,
               "limitations": ["Global dirty flags are retained; only declared numerical hashes are snapshot-verified",
                               "Unhashed transitive dependencies are not certified by this source-hash check",
                               "Transfer rows are alternative materializations; do not sum as a fused pipeline",
                               "Observer retention, bank scheduling and task-quality acceptance remain unmeasured"]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(generate(args.archive, args.output, args.source_commit), indent=2))


if __name__ == "__main__":
    main()
