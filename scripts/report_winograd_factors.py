#!/usr/bin/env python3
"""Independently audit operand-factor trials and observer-controlled replays."""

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
from report_winograd import decoder_rows, scalar_metrics, write_table


def audit_factor_calls(report):
    expected_modes = {"f4-float": (False, False), "f4-activation8": (True, False),
                      "f4-weight8": (False, True), "f4-both8": (True, True)}
    required = {(i, name) for i in range(report["settings"]["count"])
                for name in report["eligible_layers"]}
    for case in report["cases"]:
        if case["case"] == "original":
            if case["calls"]:
                raise ValueError("native reference cannot contain changed convolution calls")
            continue
        mode = expected_modes[case["case"]]
        seen = set()
        for call in case["calls"]:
            key = (call["input_index"], call["layer"])
            if key not in required or key in seen:
                raise ValueError("duplicate or unexpected changed convolution")
            seen.add(key)
            if (call["quantized_activation"], call["quantized_weight"]) != mode:
                raise ValueError("operand quantization differs from declared factor control")
            batch, channels, _, _ = call["input_shape"]
            _, outputs, height, width = call["output_shape"]
            rows = batch * math.ceil(height / 4) * math.ceil(width / 4)
            groups = 36 * rows * math.ceil(channels / 256)
            if (call["numerical_reduction_block"] != 256
                    or call["fp32_reference_partial_products"] != groups * outputs
                    or call["activation_groups_observed"] != (groups if mode[0] else 0)
                    or not call["not_a_physical_fp32_array_mode"]
                    or call.get("observer", "direct") != report["settings"].get("observer", "direct")):
                raise ValueError("inconsistent reference work or observer contract")
        if seen != required:
            raise ValueError("factor trial does not cover every declared layer and input")


def generate(archive: Path, output: Path):
    verify_all(archive)
    attachments = attachment_paths(archive)
    index = json.loads((archive / "index.json").read_text())
    evidence = json.loads((archive / "evidence.json").read_text())
    root = Path(__file__).resolve().parents[1]
    cases, inputs, provenance, lookup = [], [], [], {}
    capture_identity = None
    native_digest = None
    for entry in index["files"]:
        report = json.loads(gzip.decompress((archive / entry["archive"]).read_bytes()))
        if report["status"] != "complete":
            raise ValueError("complete campaigns required")
        captures = {attachments[item["source"]] for item in evidence["files"]
                    if item["sha256"] == report["input_sha256"]}
        if len(captures) != 1:
            raise ValueError("one byte-exact captured input container required")
        with np.load(next(iter(captures)), allow_pickle=False) as captured:
            reference = captured["raw"][:report["settings"]["count"]].copy()
        identity = (report["input_sha256"], report["settings"]["count"],
                    tuple(report["eligible_layers"]), report["checkpoint"]["repository"],
                    report["checkpoint"]["revision"])
        if capture_identity is not None and identity != capture_identity:
            raise ValueError("unmatched capture, model or changed-layer scope")
        capture_identity = identity
        commit = report["experiments"]["commit"]
        for name, expected in report["source_sha256"].items():
            data = subprocess.check_output(["git", "show", f"{commit}:scripts/{name}"], cwd=root)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"declared numerical source changed: {name}")
        if report.get("kind") == "winograd-factor-ablation":
            audit_factor_calls(report)
        campaign = Path(entry["source"]).parts[0]
        rows, input_rows, _ = decoder_rows(report, campaign, attachments)
        original = next(row for row in rows if row["case"] == "original")
        if native_digest is not None and original["raw_output_sha256"] != native_digest:
            raise ValueError("native references differ across campaigns")
        native_digest = original["raw_output_sha256"]
        for case in report["cases"]:
            path = attachments[case["arrays"].removeprefix("results/")]
            lookup[campaign, case["case"]] = path
            with np.load(path, allow_pickle=False) as arrays:
                if case["case"] == "original" and not np.array_equal(arrays["raw"], reference):
                    raise ValueError("native reference differs from captured decoder output")
                if not np.array_equal(image_conversion(arrays["raw"]), arrays["images"]):
                    raise ValueError("saved image conversion differs from BF16 semantics")
                for row in case["per_input"]:
                    if "arrays" not in row:
                        continue
                    single = attachments[row["arrays"].removeprefix("results/")]
                    with np.load(single, allow_pickle=False) as values:
                        for key in ("raw", "images"):
                            if not np.array_equal(values[key], arrays[key][row["index"]:row["index"] + 1]):
                                raise ValueError("durable per-input output differs from aggregate")
        cases.extend(rows)
        inputs.extend(input_rows)
        provenance.append({"campaign": campaign, "source_commit": commit,
                           "declared_scripts_verified": len(report["source_sha256"]),
                           "recorded_revision": report["experiments"]})
    contrasts = []
    definitions = (
        ("legacy_product_match", ("post-transform-f4-four-input-control-20261201", "int8-k256-f4-a8"),
         ("winograd-factor-f4-legacy-observer-20261201", "f4-both8")),
        ("observer_only", ("winograd-factor-f4-20261201", "f4-both8"),
         ("winograd-factor-f4-legacy-observer-20261201", "f4-both8")),
        *((f"{case}_vs_float", ("winograd-factor-f4-20261201", case),
           ("winograd-factor-f4-20261201", "f4-float"))
          for case in ("f4-activation8", "f4-weight8", "f4-both8")),
    )
    for label, left, right in definitions:
        if left not in lookup or right not in lookup:
            raise ValueError(f"missing controlled contrast: {label}")
        with np.load(lookup[left], allow_pickle=False) as a, np.load(lookup[right], allow_pickle=False) as b:
            for key in ("raw", "images"):
                contrasts.append({"contrast": label, "left": "/".join(left), "right": "/".join(right),
                                  "array": key, **scalar_metrics(a[key], b[key])})
    if not all(row["identical"] for row in contrasts if row["contrast"] == "legacy_product_match"):
        raise ValueError("matched legacy observer does not recover the historical product path")
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "cases.csv", cases)
    write_table(output / "inputs.csv", inputs)
    write_table(output / "contrasts.csv", contrasts)
    summary = {"campaigns": len(provenance), "case_containers": len(cases),
               "per_input_metrics": len(inputs), "contrasts": len(contrasts), "provenance": provenance,
               "limitations": ["Counterfactual output contrasts are not additive local error attributions",
                               "Declared source hashes do not certify every transitive dependency",
                               "Reference work counts and pixel fidelity are not target-chip energy or task quality"]}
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
