"""Decompose saved local scale-control errors without extra matrix products.

This offline diagnostic separates fixed-weight and activation/receiving errors.
It does not provide deployed observations, final-model quality or energy results.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest, round_bf16
from campaign_source_audit import verify_source
from experiment_evidence import complete_report, save_report, source_provenance
from projection_observer_evidence import indexed_calls
from projection_probe_data import arrays

MAIN = Path(__file__).resolve().parents[1]
FORMATS = ("pot", "dyadic3", "linear")
CONTRACTS = ("ideal-grid", "bf16-operand", "integer-final")


def require(value, message):
    if not value:
        raise ValueError(message)


def decompose(native, fixed, candidate, gate, residual_squared):
    weight = (fixed - native) * gate
    activation = (candidate - fixed) * gate
    total = (candidate - native) * gate
    w2 = float(np.dot(weight, weight))
    a2 = float(np.dot(activation, activation))
    t2 = float(np.dot(total, total))
    cross = float(2 * np.dot(weight, activation))
    require(
        np.isclose(t2, w2 + a2 + cross, rtol=2e-12, atol=1e-18),
        "error decomposition failed",
    )
    return {
        "weight_sse": w2,
        "activation_sse": a2,
        "total_sse": t2,
        "cross_term": cross,
        "cosine": cross / (2 * np.sqrt(w2 * a2)) if w2 and a2 else None,
        "activation_relative_norm": (
            np.sqrt(a2 / residual_squared) if residual_squared > 0 else None
        ),
        "total_relative_norm": (
            np.sqrt(t2 / residual_squared) if residual_squared > 0 else None
        ),
    }


def run(args):
    evidence = complete_report(args.evidence)
    audit = complete_report(args.audit)
    capture = complete_report(args.capture)
    require(
        audit["evidence_report_sha256"] == digest(args.evidence / "report.json"),
        "audit belongs to different evidence",
    )
    require(
        evidence["capture_report_sha256"] == digest(args.capture / "report.json"),
        "capture identity differs",
    )
    require(evidence["settings"]["formats"] == list(FORMATS), "unsupported formats")
    verify_source(evidence, MAIN)
    verify_source(audit, MAIN)
    calls = indexed_calls(capture)
    indexed_calls(evidence)
    weights = {
        w["checkpoint_key"]: arrays(args.evidence, w) for w in evidence["weights"]
    }
    report = {
        "status": "running",
        "scope": __doc__,
        **source_provenance(
            MAIN,
            (
                "analyze_projection_scale_errors.py",
                "array_evidence_audit.py",
                "campaign_source_audit.py",
                "experiment_evidence.py",
                "projection_observer_evidence.py",
                "projection_probe_data.py",
            ),
        ),
        "evidence_report_sha256": digest(args.evidence / "report.json"),
        "audit_report_sha256": digest(args.audit / "report.json"),
        "capture_report_sha256": digest(args.capture / "report.json"),
        "rows": [],
        "limitations": [
            "One saved native trajectory; selected rows are not a representative dataset",
            "Weight and activation errors are observable offline only; not proposed extra deployed products",
            "Gate application is FP64 before residual addition; native BF16 gate/add arithmetic is not reproduced",
            "Ideal-grid and operand errors are before bias; integer-final errors include bias and BF16 storage",
            "Local error alignment is not final trajectory quality, physical traffic, target speed or energy",
            "Absolute sums across differently scaled receivers are descriptive corpus summaries only",
        ],
    }
    args.output.mkdir(parents=True, exist_ok=False)
    target = args.output / "report.json"
    save_report(target, report)
    for entry in evidence["calls"]:
        identity = entry["checkpoint_key"], entry["step"]
        saved = arrays(args.evidence, entry)
        inputs = arrays(args.capture, calls[identity])
        n = len(inputs["source_rows"])
        gate = inputs["gate_rows"].astype(np.float64)
        residual2 = np.sum(inputs["skip_rows"].astype(np.float64) ** 2, axis=1)
        bias = weights[identity[0]]["bias"]
        final_native = round_bf16(
            (saved["reference_native"] + bias).astype(np.float32)
        ).astype(np.float64)
        final_fixed = round_bf16(
            (saved["reference_fixed"] + bias).astype(np.float32)
        ).astype(np.float64)
        for row in range(n):
            result = {
                "checkpoint_key": identity[0],
                "step": identity[1],
                "block": entry["block"],
                "operation": entry["operation"],
                "sample_row": row,
                "residual_squared": float(residual2[row]),
                "contracts": {},
            }
            for contract in CONTRACTS:
                final = contract == "integer-final"
                native = final_native if final else saved["reference_native"]
                fixed = final_fixed if final else saved["reference_fixed"]
                suffix = {
                    "ideal-grid": "ideal_output",
                    "bf16-operand": "stored_output",
                    "integer-final": "integer_final",
                }[contract]
                result["contracts"][contract] = {
                    fmt: decompose(
                        native[row],
                        fixed[row],
                        saved[f"{fmt}_{suffix}"][row].astype(np.float64),
                        gate[row],
                        residual2[row],
                    )
                    for fmt in FORMATS
                }
            report["rows"].append(result)
    report["summary"] = {}
    for contract in CONTRACTS:
        report["summary"][contract] = {}
        for fmt in FORMATS:
            pairs = [
                (r["contracts"][contract][fmt], r["contracts"][contract]["pot"])
                for r in report["rows"]
            ]
            report["summary"][contract][fmt] = {
                **{
                    name: sum(a[name] for a, _ in pairs)
                    for name in (
                        "weight_sse",
                        "activation_sse",
                        "total_sse",
                        "cross_term",
                    )
                },
                "activation_better_than_pot": sum(
                    a["activation_sse"] < b["activation_sse"] for a, b in pairs
                ),
                "activation_worse_than_pot": sum(
                    a["activation_sse"] > b["activation_sse"] for a, b in pairs
                ),
                "total_better_than_pot": sum(
                    a["total_sse"] < b["total_sse"] for a, b in pairs
                ),
                "total_worse_than_pot": sum(
                    a["total_sse"] > b["total_sse"] for a, b in pairs
                ),
                "activation_better_but_total_worse": sum(
                    a["activation_sse"] < b["activation_sse"]
                    and a["total_sse"] > b["total_sse"]
                    for a, b in pairs
                ),
                "negative_cross_rows": sum(a["cross_term"] < 0 for a, _ in pairs),
                "maximum_activation_relative_norm": max(
                    (
                        a["activation_relative_norm"]
                        for a, _ in pairs
                        if a["activation_relative_norm"] is not None
                    ),
                    default=None,
                ),
            }
    report["status"] = "complete"
    save_report(target, report)
    print(
        json.dumps(
            {"rows": len(report["rows"]), "summary": report["summary"]}, indent=2
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evidence", "audit", "capture", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
