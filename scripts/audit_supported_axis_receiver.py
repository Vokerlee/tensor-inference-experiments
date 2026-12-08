"""Match executed per-operator counters to a separately produced support plan.

No numerical receiver/selector/product implementation is imported. This audit
does not reconstruct output tensors from statistics. Actual numerical identities
are checked by the executing probe and preserved for replay.
"""

import argparse
import json
import math
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def check_counts(panels, planned, outputs=128):
    expected_panels = planned["panels"]
    if len(panels) != expected_panels:
        raise ValueError("different panel coverage")
    for actual, expected, multiplier in (
        ("inverse_scalar_additions", "inverse_add_vectors", outputs),
        ("source_scale_scalar_multiplies", "source_scale_vectors", outputs),
        (
            "weight_scale_scalar_multiplies",
            "weight_or_retirement_scale_vectors",
            outputs,
        ),
        ("first_assignment_vectors", "first_assignment_vectors", 1),
        ("leading_negation_vectors", "leading_negation_vectors", 1),
        ("reused_scale_vectors", "reused_scale_vectors", 1),
    ):
        if (
            sum(p[actual] for p in panels)
            != planned[expected] * expected_panels * multiplier
        ):
            raise ValueError("executed work disagrees with support plan: " + actual)
    if any(p["scale_exception_fallbacks"] for p in panels):
        raise ValueError("ideal finite-scale plan does not price an observed fallback")


def audit(screen, receivers):
    summaries = {}
    verified = 0
    for axis, report in receivers.items():
        if report["status"] != "complete" or len(report["operators"]) != 48:
            raise ValueError("complete48-operator report required")
        totals = {}
        for index, op in enumerate(report["operators"]):
            for name, case in op["cases"].items():
                if not case["baseline_exact"]:
                    raise ValueError("baseline identity failed")
                for variant, item in case["variants"].items():
                    key = name + (
                        "/precombined" if variant == "combined" else "/sequential"
                    )
                    planned = next(
                        p
                        for p in screen["operator_plans"]
                        if (p["axis"], p["operator"], p["key"]) == (axis, index, key)
                    )
                    check_counts(item["panels"], planned)
                    if variant == "supported" and (
                        item["changed_fp32_words"]
                        or item["changed_bf16_words"]
                        or item["difference_from_dense"]["sum_squared_error"]
                    ):
                        raise ValueError("supported sequential output changed")
                    expected_native = planned["array_vectors"] * planned["panels"]
                    if (
                        case["baseline_work"]["issued_native_int8_vectors"]
                        != expected_native
                    ):
                        raise ValueError("native product count differs")
                    if not math.isclose(
                        sum(item["per_region_sse"]),
                        item["metrics"]["sum_squared_error"],
                        rel_tol=1e-10,
                    ):
                        raise ValueError("regional error evidence disagrees")
                    total = totals.setdefault(
                        key,
                        dict(
                            raw_sse=0.0,
                            raw_energy=0.0,
                            arithmetic_sse=0.0,
                            baseline_energy=0.0,
                            output_words=0,
                            changed_fp32_words=0,
                            changed_bf16_words=0,
                            native_vectors=0,
                        ),
                    )
                    for field, value in (
                        ("raw_sse", item["metrics"]["sum_squared_error"]),
                        ("raw_energy", item["metrics"]["reference_squared_energy"]),
                        (
                            "arithmetic_sse",
                            item["difference_from_dense"]["sum_squared_error"],
                        ),
                        (
                            "baseline_energy",
                            item["difference_from_dense"]["reference_squared_energy"],
                        ),
                        ("output_words", item["metrics"]["output_values"]),
                        ("changed_fp32_words", item["changed_fp32_words"]),
                        ("changed_bf16_words", item["changed_bf16_words"]),
                        ("native_vectors", expected_native),
                    ):
                        total[field] += value
                    verified += 1
        for total in totals.values():
            total["pooled_raw_relative_l2"] = math.sqrt(
                total["raw_sse"] / total["raw_energy"]
            )
            total["pooled_arithmetic_relative_l2"] = math.sqrt(
                total["arithmetic_sse"] / total["baseline_energy"]
            )
        summaries[axis] = totals
    return dict(
        status="complete",
        verified_operator_cases=verified,
        axes=summaries,
        limitations=[
            "Independent accounting/aggregation; cannot recompute numerical values from fingerprints and summary statistics alone.",
            "No complete network, task quality, hardware timing, energy or achieved schedule claim. Norm-small combined-scale errors may still change BF16 stores.",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("screen", "column", "row", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    source = source_provenance(
        ROOT, (Path(__file__).name, "experiment_evidence.py", "array_evidence_audit.py")
    )
    screen = json.loads(args.screen.read_text())
    result = audit(
        screen, {a: json.loads(getattr(args, a).read_text()) for a in ("column", "row")}
    )
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            **result,
            **source,
            parents={a: digest(getattr(args, a)) for a in ("screen", "column", "row")},
        ),
    )


if __name__ == "__main__":
    main()
