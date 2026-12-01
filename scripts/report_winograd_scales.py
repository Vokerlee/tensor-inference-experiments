#!/usr/bin/env python3
"""Independently verify complete scale-format cases and retained partial runs."""

import argparse
import copy
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np

from archive_selective_reference_evidence import attachment_paths, verify_all
from report_shared_source import image_conversion
from report_winograd import decoder_rows, write_table


FORMAT_BITS = {"pot": 16, "dyadic3": 19, "linear": 32}


def audit_calls(report, case):
    if case["case"] == "original":
        if case["calls"]:
            raise ValueError("native case cannot contain modified convolution calls")
        return
    match = re.fullmatch(r"f([24])-a-(pot|dyadic3|linear)-w-(pot|dyadic3|linear)", case["case"])
    if match is None:
        raise ValueError("unknown scale-format case")
    tile, left, right = int(match[1]), match[2], match[3]
    if tile != report["settings"]["tile"]:
        raise ValueError("case tile differs from campaign")
    expected = {(index, name) for index in range(report["settings"]["count"])
                for name in report["eligible_layers"]}
    seen = set()
    for call in case["calls"]:
        key = call["input_index"], call["layer"]
        if key in seen or key not in expected:
            raise ValueError("duplicate or unexpected convolution call")
        seen.add(key)
        batch, channels, _, _ = call["input_shape"]
        _, outputs, height, width = call["output_shape"]
        groups = (tile + 2) ** 2 * batch * math.ceil(height / tile) * math.ceil(width / tile) * math.ceil(channels / 256)
        weights = (tile + 2) ** 2 * math.ceil(channels / 256) * outputs
        required = {"K": 256, "N": 128, "activation_bits": 8, "weight_bits": 8,
                    "activation_format": left, "weight_format": right,
                    "activation_groups": groups, "weight_groups": weights,
                    "activation_scale_bits_per_group": FORMAT_BITS[left],
                    "weight_scale_bits_per_group": FORMAT_BITS[right],
                    "activation_scale_logical_bits": groups * FORMAT_BITS[left],
                    "weight_scale_logical_bits": weights * FORMAT_BITS[right],
                    "integer_partial_vectors": groups * math.ceil(outputs / 128),
                    "output_dequant_scalar_multiplications": 2 * groups * outputs}
        if any(call.get(name) != value for name, value in required.items()):
            raise ValueError("scale format or conditional work/metadata mismatch")
    if seen != expected:
        raise ValueError("incomplete changed-layer/input coverage")


def generate(archive: Path, output: Path):
    verify_all(archive)
    attachments = attachment_paths(archive)
    index = json.loads((archive / "index.json").read_text())
    evidence = json.loads((archive / "evidence.json").read_text())
    root = Path(__file__).resolve().parents[1]
    cases, inputs, provenance = [], [], []
    identity = None
    references = {}
    for entry in index["files"]:
        report = json.loads(gzip.decompress((archive / entry["archive"]).read_bytes()))
        if report["kind"] != "winograd-scale-format" or report["experiments"]["dirty"]:
            raise ValueError("clean scale-format numerical source required")
        current = (report["input_sha256"], report["settings"]["count"],
                   tuple(report["eligible_layers"]), report["checkpoint"])
        if identity is not None and current != identity:
            raise ValueError("unmatched capture, model or changed-layer scope")
        identity = current
        captures = {attachments[row["source"]] for row in evidence["files"]
                    if row["sha256"] == report["input_sha256"]}
        if len(captures) != 1:
            raise ValueError("byte-exact captured input container required")
        with np.load(next(iter(captures)), allow_pickle=False) as captured:
            reference = captured["raw"][:report["settings"]["count"]].copy()
        commit = report["experiments"]["commit"]
        for name, expected in report["source_sha256"].items():
            data = subprocess.check_output(["git", "show", f"{commit}:scripts/{name}"], cwd=root)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("numerical source hash differs from recorded commit")
        campaign = Path(entry["source"]).parts[0]
        complete = copy.deepcopy(report)
        complete["cases"] = [case for case in report["cases"] if case["status"] == "complete"]
        excluded = [case["case"] for case in report["cases"] if case["status"] != "complete"]
        if not complete["cases"] or complete["cases"][0]["case"] != "original":
            raise ValueError("complete native reference required")
        for case in complete["cases"]:
            audit_calls(report, case)
            with np.load(attachments[case["arrays"].removeprefix("results/")], allow_pickle=False) as data:
                if not np.array_equal(image_conversion(data["raw"]), data["images"]):
                    raise ValueError("image conversion differs from BF16 semantics")
                for row in case["per_input"]:
                    with np.load(attachments[row["arrays"].removeprefix("results/")], allow_pickle=False) as single:
                        for key in ("raw", "images"):
                            if not np.array_equal(single[key], data[key][row["index"]:row["index"] + 1]):
                                raise ValueError("durable per-input output differs from aggregate")
                if case["case"] == "original":
                    if not np.array_equal(data["raw"], reference):
                        raise ValueError("native reference differs from captured decoder output")
                    raw = hashlib.sha256(data["raw"].tobytes()).hexdigest()
                    references[campaign] = raw
        rows, per_input, _ = decoder_rows(complete, campaign, attachments)
        cases.extend(rows)
        inputs.extend(per_input)
        provenance.append({"campaign": campaign, "source_commit": commit,
                           "recorded_status": report["status"], "complete_cases": len(complete["cases"]),
                           "excluded_incomplete_cases": excluded})
    if len(set(references.values())) != 1:
        raise ValueError("native references differ across scale trials")
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "cases.csv", cases)
    write_table(output / "inputs.csv", inputs)
    summary = {"campaigns": len(provenance), "complete_cases": len(cases),
               "per_input_metrics": len(inputs), "provenance": provenance,
               "limitations": ["Interrupted cases are preserved but excluded from full-case comparisons",
                               "Metadata sizes describe conditional logical representations, not minimum encodings",
                               "Identical native references do not establish an independent task-quality benchmark",
                               "Work/format checks do not certify target timing, energy or all transitive sources"]}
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
