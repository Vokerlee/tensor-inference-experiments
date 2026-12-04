"""Paired source-policy outcomes and explicit conditional byte denominators.

Unchanged FP32 edges are illustrative materialization scenarios, not a proved
schedule. Bytes are not target energy. Discovery and heldout groups remain
separate; no statistical winner is inferred from a few changed predictions.
"""

import argparse
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import complete_report, save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def outcomes(logits, reference, targets):
    pred, old = logits.argmax(-1), reference.argmax(-1)
    right, previous_right = pred == targets, old == targets
    error = logits.astype(np.float64) - reference.astype(np.float64)
    return {
        "prediction_changes": int((pred != old).sum()),
        "became_correct": int((right & ~previous_right).sum()),
        "became_wrong": int((~right & previous_right).sum()),
        "changed_but_both_wrong": int(((pred != old) & ~right & ~previous_right).sum()),
        "logit_relative_l2": float(
            np.linalg.norm(error) / np.linalg.norm(reference.astype(np.float64))
        ),
        "changed_indices": np.flatnonzero(pred != old).tolist(),
    }


def main_arrays(directory, case):
    relative = Path(case["arrays"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("unsafe output container path")
    path = directory / relative
    if digest(path) != case["arrays_sha256"]:
        raise ValueError("output container identity differs")
    # Full source shards were checked by the bound numerical audit. Only main
    # outputs are loaded here; traces are neither copied nor decoded again.
    with np.load(path, allow_pickle=False) as data:
        return data["logits"], data["targets"]


def run(args):
    groups = []
    for path in args.comparison:
        comparison = complete_report(path)
        values = {}
        for item in comparison["inputs"]:
            directory = args.results_root / item["campaign"]
            audit_dir = args.results_root / item["audit"]
            evidence, audit = complete_report(directory), complete_report(audit_dir)
            if (
                digest(directory / "report.json") != item["campaign_sha256"]
                or digest(audit_dir / "report.json") != item["audit_sha256"]
                or audit["evidence_sha256"] != item["campaign_sha256"]
            ):
                raise ValueError("comparison evidence/audit binding differs")
            policy = evidence["settings"]["grn_storage_policy"]
            if policy in values:
                raise ValueError("duplicate policy in one comparison")
            case = next(c for c in evidence["cases"] if c["case"] == "fine8")
            logits, targets = main_arrays(directory, case)
            calls = case["grn_calls"]
            values[policy] = {
                "logits": logits,
                "targets": targets,
                "source_bytes_per_image": sum(
                    c["conditional_source_bytes"]["compact_total_bytes"] for c in calls
                )
                / len(targets),
                "fp32_source_bytes_per_image": sum(
                    c["original_fp32_bytes"] for c in calls
                )
                / len(targets),
            }
        teacher, competitor = values["fine8"], values[args.competitor]
        rows = []
        for policy, value in values.items():
            if not np.array_equal(value["targets"], teacher["targets"]):
                raise ValueError("paired target order differs")
            q0, q = teacher["source_bytes_per_image"], value["source_bytes_per_image"]
            p = value["fp32_source_bytes_per_image"]
            if p != teacher["fp32_source_bytes_per_image"]:
                raise ValueError("unchanged source geometry differs")
            rows.append(
                {
                    "policy": policy,
                    "samples": len(value["targets"]),
                    "source_bytes_per_image": q,
                    "vs_fine_source": outcomes(
                        value["logits"], teacher["logits"], value["targets"]
                    ),
                    "vs_competitor": outcomes(
                        value["logits"], competitor["logits"], value["targets"]
                    ),
                    "conditional_two_source_edges": [
                        {
                            "unchanged_fp32_edges": k,
                            "baseline_bytes": k * p + 2 * q0,
                            "candidate_bytes": k * p + 2 * q,
                            "byte_saving_fraction": 2 * (q0 - q) / (k * p + 2 * q0),
                        }
                        for k in (0, 2, 4)
                    ],
                }
            )
        groups.append(
            {
                "comparison": path.name,
                "comparison_sha256": digest(path / "report.json"),
                "rows": rows,
            }
        )
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        {
            "status": "complete",
            "scope": __doc__,
            **source_provenance(
                ROOT,
                (
                    "summarize_source_policy_frontiers.py",
                    "array_evidence_audit.py",
                    "experiment_evidence.py",
                ),
            ),
            "competitor": args.competitor,
            "groups": groups,
            "limitations": [
                "Full source audits inherit model execution and unsampled source construction",
                "Conditional byte counts omit weights, other operations, bank alignment, observer/decoder work and unspecified lifetimes",
                "Different source policies follow different intermediate trajectories; these are paired final outcomes, not equal-input per-layer errors",
            ],
        },
    )
    print("Recorded", len(groups), "separate paired groups", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, nargs="+", required=True)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--competitor", default="uniform6")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
