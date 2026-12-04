"""Bind repeated CPU controls and summarize independently audited outcomes."""

import argparse
from pathlib import Path

from array_evidence_audit import array_identity, digest
from experiment_evidence import complete_report, save_report, source_provenance
from projection_probe_data import arrays

ROOT = Path(__file__).resolve().parents[1]


def run(args):
    if len(args.evidence) != len(args.audit) or not args.evidence:
        raise ValueError("matching nonempty campaign/audit lists required")
    common = None
    controls = {}
    rows = []
    repeated = []
    inputs = []
    for campaign, audit_dir in zip(args.evidence, args.audit, strict=True):
        evidence = complete_report(campaign)
        audit = complete_report(audit_dir)
        if audit["evidence_sha256"] != digest(campaign / "report.json"):
            raise ValueError("audit belongs to another campaign")
        identity = {
            "checkpoint": evidence["checkpoint"],
            "dataset": evidence["dataset"],
            "environment": evidence["environment"],
        }
        if common is not None and identity != common:
            raise ValueError(
                "campaign checkpoint, inputs or arithmetic environment differs"
            )
        common = identity
        inputs.append(
            {
                "campaign": campaign.name,
                "campaign_sha256": digest(campaign / "report.json"),
                "audit": audit_dir.name,
                "audit_sha256": digest(audit_dir / "report.json"),
            }
        )
        for case in evidence["cases"]:
            name = case["case"]
            if name in ("original", "fine8"):
                value = arrays(campaign, case)["logits"]
                if name in controls:
                    if value.tobytes() != controls[name].tobytes():
                        raise ValueError("repeated control logits differ")
                    repeated.append(
                        {
                            "case": name,
                            "campaign": campaign.name,
                            "byte_identical": True,
                            "identity": array_identity(value),
                        }
                    )
                else:
                    controls[name] = value
            measured = audit["cases"][name]
            totals = case["totals"]
            count = totals["source_values"]
            rows.append(
                {
                    "campaign": campaign.name,
                    "case": name,
                    "top1_correct": case["vs_native"]["top1_correct"],
                    "samples": audit["samples"],
                    "native_prediction_agreement": case["vs_native"][
                        "top1_reference_agreement"
                    ],
                    "logit_relative_l2_vs_native_float64": measured[
                        "logit_relative_l2_vs_native_float64"
                    ],
                    "coarse_whole_model_logical_mac_share": measured[
                        "coarse_share_whole_model_logical_macs"
                    ],
                    "eligible_source_zero_fraction": (
                        totals["selected_zero_values"] / count if count else None
                    ),
                    "same_path_fine_zero_fraction": (
                        totals["fine_zero_values"] / count if count else None
                    ),
                    "poststore_budget_diagnostic_violations": totals[
                        "poststore_budget_violations"
                    ],
                    "summary_array_bytes_constructed": totals["summary_array_bytes"],
                }
            )
    args.output.mkdir(parents=True, exist_ok=False)
    result = {
        "status": "complete",
        **source_provenance(
            ROOT,
            (
                "compare_code_budget_campaigns.py",
                "array_evidence_audit.py",
                "experiment_evidence.py",
                "projection_probe_data.py",
            ),
        ),
        "scope": __doc__,
        "inputs": inputs,
        "repeated_controls": repeated,
        "rows": rows,
        "limitations": [
            "Audits inherit model execution and source-level decisions",
            "Small fixed subset and source-budget tests are not full ImageNet or universal quality guarantees",
            "Coarse MAC share and zeros are logical opportunities, not hardware speed/energy measurements",
            "Periodic/phase rates are measured and need not equal adaptive rates exactly",
        ],
    }
    save_report(args.output / "report.json", result)
    print(
        "Repeated controls byte-identical:",
        len(repeated),
        "; recorded cases:",
        len(rows),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, nargs="+", required=True)
    parser.add_argument("--audit", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
