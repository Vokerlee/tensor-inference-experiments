#!/usr/bin/env python3
"""Reconstruct archived affine F2 guards, work counts and actual FP32 products."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
import numpy as np
from safetensors import safe_open

from affine_temporal_numpy_audit import audit_call
from report_headroom_temporal import verify_source
from report_source_codec import load_archives
from report_winograd import write_table


def policy_rows(report):
    groups = {}
    for row in report["rows"]:
        groups.setdefault(
            (row["mode"], row.get("weight_mode", "original-weights")), []
        ).append(row)
    results = []
    fields = (
        "strong_union_vectors",
        "affine_union_vectors",
        "saved_vectors",
        "correction_vector_updates",
        "weight_correction_vector_updates",
        "incremental_saved_over_source_affine",
        "incremental_saved_over_strict_joint",
    )
    for (mode, weight_mode), rows in groups.items():
        totals = {field: sum(row.get(field, 0) for row in rows) for field in fields}
        results.append(
            {
                "mode": mode,
                "weight_mode": weight_mode,
                "records": len(rows),
                **totals,
                "additional_vector_saving_fraction": totals["saved_vectors"]
                / totals["strong_union_vectors"],
                "vector_correction_updates_per_saved_array_vector": (
                    totals["correction_vector_updates"]
                    + totals["weight_correction_vector_updates"]
                )
                / max(1, totals["saved_vectors"]),
            }
        )
    return results


def generate(archive, capture_archive, output):
    documents, attachments, provenance = load_archives([archive, capture_archive])
    campaigns = [
        entry
        for entry in documents
        if entry[2].get("kind") == "affine-temporal-representability-screen"
    ]
    captures = [
        entry
        for entry in documents
        if entry[2].get("kind") == "wan-real-video-causal-capture"
    ]
    if not campaigns or len(captures) != 1:
        raise ValueError("affine screens and one native capture required")
    capture_name, capture_entry, capture = captures[0]
    root = Path(__file__).resolve().parents[1]
    verify_source(capture, root)
    checkpoint = capture["checkpoint"]
    weight_path = Path(
        hf_hub_download(
            checkpoint["repository"],
            "vae/diffusion_pytorch_model.safetensors",
            revision=checkpoint["revision"],
            local_files_only=True,
        )
    )
    if (
        hashlib.sha256(weight_path.read_bytes()).hexdigest()
        != checkpoint["files_sha256"]["vae/diffusion_pytorch_model.safetensors"]
    ):
        raise ValueError("pinned model weights changed")
    expected = [
        index for index, call in enumerate(capture["calls"]) if "arrays" in call
    ]
    cases, audited, policies = [], [], []
    with safe_open(weight_path, framework="pt", device="cpu") as weights:
        cache = {}
        for name, _, report in campaigns:
            verify_source(report, root)
            if (
                report["capture_sha256"] != capture_entry["source_sha256"]
                or report["checkpoint"] != checkpoint
                or report["settings"]["source_bits"] != 8
                or report["settings"]["weight_bits"] != 7
                or report["settings"]["k_order"] != "tap-major"
                or [entry["call"] for entry in report["evidence"]] != expected
                or {row["call"] for row in report["rows"]} != set(expected)
            ):
                raise ValueError(
                    "complete matched tap-major A8/W7 native sample coverage required"
                )
            audits = []
            for evidence in report["evidence"]:
                index = evidence["call"]
                call = capture["calls"][index]
                if evidence["layer"] != call["layer"]:
                    raise ValueError("evidence layer differs from native call")
                source_path = attachments[f'{capture_name}/{call["arrays"]}']
                decision_path = attachments[evidence["arrays"].removeprefix("results/")]
                for path, digest in (
                    (source_path, call["arrays_sha256"]),
                    (decision_path, evidence["arrays_sha256"]),
                ):
                    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                        raise ValueError("native source or decision arrays changed")
                layer = call["layer"]
                if layer not in cache:
                    cache[layer] = (
                        weights.get_tensor(f"decoder.{layer}.weight")
                        .bfloat16()
                        .float()
                        .numpy()
                        .astype(np.float64)
                    )
                rows = [row for row in report["rows"] if row["call"] == index]
                with np.load(source_path, allow_pickle=False) as sample, np.load(
                    decision_path, allow_pickle=False
                ) as arrays:
                    variants = 4 if report["schema"] >= 2 else 2
                    windows = (cache[layer].shape[0] + 127) // 128
                    if len(rows) != len(sample["source"]) * windows * variants:
                        raise ValueError(
                            "complete unique per-pair/window policies required"
                        )
                    audits.append(
                        {
                            "campaign": name,
                            "call": index,
                            **audit_call(
                                call,
                                sample,
                                cache[layer],
                                rows,
                                arrays,
                                report["schema"],
                                report["settings"].get("wider_aligned_source", False),
                            ),
                        }
                    )
            cases.append(
                {
                    "campaign": name,
                    "checked_calls": len(audits),
                    "checked_policy_records": sum(row["policies"] for row in audits),
                    "bit_exact_rewritten_rows": sum(
                        row["bit_exact_rewritten_rows"] for row in audits
                    ),
                }
            )
            policies.extend({"campaign": name, **row} for row in policy_rows(report))
            audited.extend(audits)
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "calls.csv", audited)
    write_table(output / "policies.csv", policies)
    summary = {
        "schema": 1,
        "campaigns": cases,
        "policies": policies,
        "archive_provenance": provenance,
        "limitations": [
            "Independent NumPy original-value rounding and physical K/N preparation reconstruct all policy masks/counts",
            "Every selected row is also executed with actual FP32 core/scalar-vector/inverse operations and compared byte for byte with the direct per-K FP32 computation",
            "Rows from different policies/campaigns can overlap; checked rows are arithmetic cases, not independent samples",
            "Native INT8/BF16-to-FP32 engine and complete changed-network replay remain separate verification",
            "Sampled vector savings are additional to the direct/four/five union, not energy or target speed",
            "Prepared coefficients, reductions, compaction, mode setup and output updates require hardware accounting",
            "Affine Winograd hardware correction is existing prior art; this screen establishes no novelty",
        ],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(cases), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--capture-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.archive, args.capture_archive, args.output)


if __name__ == "__main__":
    main()
