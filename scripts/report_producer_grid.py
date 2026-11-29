#!/usr/bin/env python3
"""Independently audit preserved producer-grid operator outputs and controls."""

import argparse
import json
from pathlib import Path

import numpy as np

from activation_pilot import digest
from archive_selective_reference_evidence import relative_path
from report_winograd import audit_fields, scalar_metrics, write_table


def audit(report_path: Path) -> list[dict]:
    report = json.loads(report_path.read_text())
    if report["status"] != "complete":
        raise ValueError("complete producer-grid report required")
    reference_path = report_path.parent / "reference.npz"
    if digest(reference_path) != report["reference_sha256"]:
        raise ValueError("reference array changed")
    with np.load(reference_path, allow_pickle=False) as archive:
        reference = archive["output"].copy()
    rows, outputs = [], {}
    cases = report["cases"]
    if len({case["name"] for case in cases}) != len(cases):
        raise ValueError("duplicate case name")
    for case in cases:
        path = report_path.parent / relative_path(case["array"])
        if digest(path) != case["array_sha256"]:
            raise ValueError("case array changed")
        with np.load(path, allow_pickle=False) as archive:
            values = archive["output"].copy()
        if values.shape != reference.shape or not np.isfinite(values).all():
            raise ValueError("finite case array with reference shape required")
        audit_fields(scalar_metrics(values, reference), case["vs_original"])
        outputs[case["name"]] = values
    for case in cases:
        row = {"case": case["name"], "relative_mse": case["vs_original"]["relative_mse"],
               "maximum_absolute_error": case["vs_original"]["maximum_absolute_error"],
               **case["statistics"]}
        if "vs_same_source_float_transform" in case:
            control = case["name"].rsplit("-w", 1)[0] + "-float"
            if control not in outputs:
                raise ValueError("matched same-source floating control missing")
            actual = scalar_metrics(outputs[case["name"]], outputs[control])
            audit_fields(actual, case["vs_same_source_float_transform"])
            row["identical_to_same_source_float_transform"] = actual["identical"]
            row["relative_mse_to_same_source_float_transform"] = actual["relative_mse"]
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = audit(args.report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_table(args.output, rows)
    print(f"Audited {len(rows)} cases and their matched controls")


if __name__ == "__main__":
    main()
