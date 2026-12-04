"""Bind repeated CPU controls and summarize independently audited outcomes."""

import argparse
from pathlib import Path

from array_evidence_audit import array_identity, digest
from experiment_evidence import complete_report, save_report, source_provenance
from projection_probe_data import arrays

ROOT = Path(__file__).resolve().parents[1]


def selected_source_bytes(call):
    if "conditional_source_bytes" in call:
        return call["conditional_source_bytes"]["compact_total_bytes"]
    if call["mode"] == "fp32-order":
        return call["original_fp32_bytes"]
    if call["mode"].startswith("bf16-"):
        return call["original_fp32_bytes"] // 2
    return call["hypothetical_compact_int8_scale_bytes"]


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
        settings = {
            "weights_int8": False,
            "grn_storage": "none",
            "grn_storage_group": 256,
            "grn_storage_policy": "fine8",
            "sample_offset_per_class": 0,
            **evidence["settings"],
        }
        settings.pop("cases")
        variant = None
        if args.variant_setting:
            fields = args.variant_setting.split(",")
            if len(set(fields)) != len(fields) or not all(
                field in settings for field in fields
            ):
                raise ValueError("variant setting is missing from a campaign")
            variants = {field: settings.pop(field) for field in fields}
            variant = variants[fields[0]] if len(fields) == 1 else variants
        identity["settings_except_declared_variant"] = settings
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
        if not set(args.controls).issubset(c["case"] for c in evidence["cases"]):
            raise ValueError("declared control missing from campaign")
        for case in evidence["cases"]:
            name = case["case"]
            if name in args.controls:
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
                    "variant": variant,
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
                    "grn_calls": len(case.get("grn_calls", [])),
                    "grn_original_fp32_bytes": sum(
                        c["original_fp32_bytes"] for c in case.get("grn_calls", [])
                    ),
                    "grn_compact_int8_scale_bytes": sum(
                        c["hypothetical_compact_int8_scale_bytes"]
                        for c in case.get("grn_calls", [])
                    ),
                    "grn_selected_source_bytes": sum(
                        selected_source_bytes(c) for c in case.get("grn_calls", [])
                    ),
                    "grn_bf16_exponent32_counted_bytes": sum(
                        c.get("lossless_bf16_exponent32", {}).get("encoded_bytes", 0)
                        for c in case.get("grn_calls", [])
                    ),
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
        "controls": args.controls,
        "variant_setting": args.variant_setting,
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
    parser.add_argument("--controls", nargs="+", default=["original", "fine8"])
    parser.add_argument("--variant-setting")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
