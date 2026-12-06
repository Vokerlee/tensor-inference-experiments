"""Pool verified operator errors while retaining layer-wise counterexamples."""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def pooled(metrics):
    squared = sum(m["sum_squared_error"] for m in metrics)
    energy = sum(m["reference_squared_energy"] for m in metrics)
    if energy <= 0:
        raise ValueError("positive reference energy required")
    return dict(
        sum_squared_error=squared,
        reference_squared_energy=energy,
        relative_l2=float(np.sqrt(squared / energy)),
    )


def capture_summary(operators):
    raw = pooled([o["inherited_post8"]["metrics"] for o in operators])
    raw["matrix_vectors"] = sum(
        o["inherited_post8"]["issued_vectors"] for o in operators
    )
    bf16 = pooled([o["inherited_bf16"] for o in operators])
    cases = []
    for h in (0, 1, 2, 6):
        rows = [next(c for c in o["cases"] if c["headroom"] == h) for o in operators]
        h6 = [next(c for c in o["cases"] if c["headroom"] == 6) for o in operators]
        result = dict(
            headroom=h,
            metrics=pooled([c["metrics"] for c in rows]),
            routes=[],
            layers=[],
        )
        for o, c, base in zip(operators, rows, h6, strict=True):
            ratio = c["metrics"]["relative_l2"] / base["metrics"]["relative_l2"]
            raw_ratio = (
                c["metrics"]["relative_l2"]
                / o["inherited_post8"]["metrics"]["relative_l2"]
            )
            result["layers"].append(
                dict(
                    layer=o["layer"],
                    relative_l2=c["metrics"]["relative_l2"],
                    error_ratio_to_h6=ratio,
                    error_ratio_to_raw_post8=raw_ratio,
                )
            )
        result["layers_better_than_raw"] = sum(
            x["error_ratio_to_raw_post8"] < 1 for x in result["layers"]
        )
        result["worst_error_ratio_to_h6"] = max(
            x["error_ratio_to_h6"] for x in result["layers"]
        )
        for index, threshold in enumerate((0, 1, 2, 4, 8)):
            routes = [c["routes"][index] for c in rows]
            result["routes"].append(
                dict(
                    threshold=threshold,
                    matrix_vectors=sum(r["issued_vectors"] for r in routes),
                    vector_steps=sum(
                        r["padded_vector_correction_steps"] for r in routes
                    ),
                    rhs_row_read_bytes=sum(r["rhs_row_read_bytes"] for r in routes),
                    replaced_matrix_vectors=sum(
                        r["sparse_correction_vectors"] for r in routes
                    ),
                    maximum_correction_coefficient=max(
                        r["maximum_sparse_coefficient"] for r in routes
                    ),
                )
            )
        cases.append(result)
    return dict(raw_post8=raw, bf16=bf16, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    source = json.loads(args.source.read_text())
    audit = json.loads(args.audit.read_text())
    assert (
        source["status"] == audit["status"] == "complete"
        and len(source["operators"]) == len(audit["operators"]) == 48
    )
    assert audit["source_report_sha256"] == digest(args.source)
    for o, checked in zip(source["operators"], audit["operators"], strict=True):
        assert (o["capture"], o["layer"]) == (
            checked["capture"],
            checked["layer"],
        ) and checked["passed"]
        for case in o["cases"]:
            for index, route in enumerate(case["routes"]):
                for key in (
                    "issued_vectors",
                    "sparse_correction_vectors",
                    "padded_vector_correction_steps",
                    "rhs_row_read_bytes",
                ):
                    assert route[key] == sum(
                        g["routes"][index][key] for g in case["groups"]
                    )
    report = dict(
        status="complete",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        audit_report=str(args.audit.resolve().relative_to(ROOT)),
        audit_report_sha256=digest(args.audit),
        captures=[
            dict(
                capture=c,
                **capture_summary([o for o in source["operators"] if o["capture"] == c])
            )
            for c in (0, 1)
        ],
        limitations=[
            "Pooled operator error is not final-network task quality; all layer-wise ratios and weak cases are retained.",
            "Matrix work, vector steps and RHS reads are distinct resources, not interchangeable cycles or energy.",
            "BF16 and post8 baselines are inherited matched frozen-operator evidence; complete frontend/memory and physical schedules remain separate.",
        ]
    )
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
