#!/usr/bin/env python3
"""Independently audit zero-gated observer source, states and work ledgers.

NumPy-only reconstruction uses ordinary integer coefficient products, including
for descriptors executed as shifts by the producer. No receiving GEMM executes.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest, write_table
from campaign_source_audit import verify_source
from integer_observer_audit import FORMATS, audit_record
from paired_observer_policy_audit import match_fields


ROOT = Path(__file__).resolve().parents[1]


def generate(campaign, parent_directory, output):
    report = json.loads((campaign / "report.json").read_text())
    parent = json.loads((parent_directory / "report.json").read_text())
    source = verify_source(report, ROOT)
    verify_source(parent, ROOT)
    if (
        report["kind"] != "integer-observer-gating-probe"
        or parent["kind"] != "paired-error-observer-probe"
    ):
        raise ValueError("matching integer/parent observer campaigns required")
    if digest(parent_directory / "report.json") != report["parent_report_sha256"]:
        raise ValueError("parent campaign changed")
    if any(report[key] != parent[key] for key in ("checkpoint", "label_engine")):
        raise ValueError("parent model/label-engine provenance differs")
    formats = report["formats"]
    if (
        not isinstance(formats, list)
        or not formats
        or len(set(formats)) != len(formats)
        or any(x not in FORMATS for x in formats)
    ):
        raise ValueError("unique known integer formats required")
    expected_order = [
        (op["operator"], family["family"], format)
        for op in parent["operators"]
        for family in op["families"]
        for format in formats
    ]
    if [
        (row["operator"], row["family"], row["format"]) for row in report["rows"]
    ] != expected_order:
        raise ValueError("complete ordered unique observer rows required")
    models = {
        (row["operator"], row["family"]): row
        for row in parent["rows"]
        if row["rank"] == 1 and row["format"] == "fp64"
    }
    operators = {row["operator"]: row for row in parent["operators"]}
    rows = []
    for row in report["rows"]:
        op = operators[row["operator"]]
        family = next(x for x in op["families"] if x["family"] == row["family"])
        factor = models[(row["operator"], row["family"])]
        directory = Path(f"operator{op['operator']:03d}")
        ip, mp = directory / family["arrays"], directory / factor["arrays"]
        target = directory / f"{row['family']}-{row['format']}.npz"
        match_fields(
            row,
            {
                "layer": op["layer"],
                "narrow_control": op["narrow_control"],
                "input_arrays": str(ip),
                "input_arrays_sha256": family["arrays_sha256"],
                "factor_arrays": str(mp),
                "factor_arrays_sha256": factor["arrays_sha256"],
                "arrays": str(target),
            },
            "frozen source/factor provenance differs",
        )
        for path, sha in (
            (parent_directory / ip, row["input_arrays_sha256"]),
            (parent_directory / mp, row["factor_arrays_sha256"]),
            (campaign / target, row["arrays_sha256"]),
        ):
            if digest(path) != sha:
                raise ValueError("source, factor or state container changed")
        with np.load(parent_directory / ip, allow_pickle=False) as inp, np.load(
            parent_directory / mp, allow_pickle=False
        ) as model, np.load(campaign / target, allow_pickle=False) as saved:
            checked = audit_record(dict(inp), dict(model), dict(saved), row)
        rows.append(
            {
                "operator": row["operator"],
                "layer": row["layer"],
                "family": row["family"],
                "format": row["format"],
                "narrow_control": row["narrow_control"],
                **checked,
                "dense_coefficient_products": row["dense_work"][
                    "integer_coefficient_multiplications"
                ],
                "gated_coefficient_products": row["gated_work"][
                    "integer_coefficient_multiplications"
                ],
                "dense_component_squares": row["dense_work"][
                    "integer_component_squares"
                ],
                "gated_component_squares": row["gated_work"][
                    "integer_component_squares"
                ],
                "gathered_source_code_values": row["gated_work"][
                    "observer_gathered_source_code_values"
                ],
                "scattered_diagnostic_component_values": row["gated_work"][
                    "observer_scattered_diagnostic_component_values"
                ],
            }
        )
    summary = {
        "status": "pass",
        "source_commit": source,
        "campaign_report_sha256": digest(campaign / "report.json"),
        "parent_report_sha256": digest(parent_directory / "report.json"),
        "state_containers_checked": len(rows),
        "rows": rows,
        "auditor_sha256": {
            name: digest(ROOT / "scripts" / name)
            for name in (
                "report_integer_observer_gating.py",
                "integer_observer_audit.py",
                "array_evidence_audit.py",
                "campaign_source_audit.py",
                "paired_observer_policy_audit.py",
            )
        },
        "limitations": [
            "Exact source, flag, metadata and integer-state reconstruction from frozen factors; not factor preparation from checkpoint weights",
            "FP32 postscale energies compare within8machineeps, not floating byte identity across NumPy/Torch reduction trees",
            "Dense/gated byte identity is also checked by the producer; no full-graph replay or hardware energy is audited",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "rows.csv", rows)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = generate(args.campaign, args.parent, args.output)
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}))


if __name__ == "__main__":
    main()
