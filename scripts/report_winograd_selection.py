#!/usr/bin/env python3
"""Audit and summarize frozen common-output Winograd selection probes.

This program reads saved arrays only. No model downloads, Torch execution or
target latency/energy estimates are involved. Full candidate products are
offline evidence, not inputs to a proposed deployed observer.
"""

import argparse
import csv
import hashlib
import json
from math import ceil
from pathlib import Path
import subprocess

import numpy as np

from winograd_selection_audit import DTYPE_BYTES, audit_operator, oracle_switch


ROOT = Path(__file__).resolve().parents[1]
LIMITS = (1, 1.25, 2, 4, 10)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def quantiles(values):
    return np.quantile(values, [0, 0.1, 0.5, 0.9, 1]).tolist()


def generate(campaign, output):
    report_path = campaign / "report.json"
    report = json.loads(report_path.read_text())
    if (
        report["status"] != "complete"
        or report["kind"] != "sana-common-output-winograd-selection-probe"
        or not report["native_matches_capture"]
        or report["experiments"]["dirty"]
        or report["engine"]["dirty"]
    ):
        raise ValueError("complete clean-source native-region probe required")
    for name, expected in report["source_sha256"].items():
        source = subprocess.check_output(
            ["git", "show", report["experiments"]["commit"] + ":scripts/" + name],
            cwd=ROOT,
        )
        if hashlib.sha256(source).hexdigest() != expected:
            raise ValueError("executed source closure changed")
    with (campaign / "rows.csv").open(newline="") as stream:
        saved = list(csv.DictReader(stream))
    declared = [
        {key: str(value) for key, value in row.items()} for row in report["rows"]
    ]
    if saved != declared:
        raise ValueError("CSV and JSON records differ")
    ranks = report["settings"]["ranks"]
    operators, layer_oracles = [], []
    base_errors, f4_errors, base_vectors, f4_vectors = [], [], [], []
    observations = {(dtype, rank): [[], []] for dtype in DTYPE_BYTES for rank in ranks}
    linear_work = {rank: 0 for rank in ranks}
    max_metadata = {rank: 0 for rank in ranks}
    for number, operator in enumerate(report["operators"]):
        path = campaign / operator["arrays"]
        if path.name != operator["arrays"] or digest(path) != operator["arrays_sha256"]:
            raise ValueError("operator evidence changed or escaped its directory")
        rows = [row for row in report["rows"] if row["operator"] == number]
        with np.load(path, allow_pickle=False) as arrays:
            errors = audit_operator(arrays, operator, rows, number, ranks)
            count, channels = arrays["patches"].shape[:2]
            outputs = operator["output_shape"][1]
            narrow = operator["shape_only_bf16_f4_preferred_to_int8_f2"]
            baseline = "f4-bf16" if narrow else "f2-linear"
            bv = (
                operator["f4_bf16_work"]["bf16_partial_vectors"] // count
                if narrow
                else 64 * ceil(channels / 256) * ceil(outputs / 128)
            )
            cv = 36 * ceil(channels / 256) * ceil(outputs / 128)
            base, candidate = errors[baseline], errors["f4-linear"]
            base_errors.extend(base)
            f4_errors.extend(candidate)
            base_vectors.extend([bv] * count)
            f4_vectors.extend([cv] * count)
            for limit in LIMITS:
                layer_oracles.append(
                    {
                        "layer": operator["layer"],
                        "baseline": baseline,
                        **oracle_switch(
                            base,
                            candidate,
                            np.full(count, bv),
                            np.full(count, cv),
                            limit,
                        ),
                    }
                )
            operators.append(
                {
                    "layer": operator["layer"],
                    "sample_regions": count,
                    "baseline": baseline,
                    "baseline_vectors_per_region": bv,
                    "f4_int8_vectors_per_region": cv,
                    "f4_to_baseline_sse_quantiles": quantiles(candidate / base),
                    "candidate_sample_sse": {
                        key: float(value.sum()) for key, value in errors.items()
                    },
                }
            )
            if cv < bv:
                for rank in ranks:
                    linear_work[rank] += count * 172 * channels * rank
                    max_metadata[rank] = max(max_metadata[rank], 172 * channels * rank)
            for dtype, rank in observations:
                for index, name in enumerate(("f2-linear", "f4-linear")):
                    value = arrays[f"{name}-{dtype}-observation"][:, :rank]
                    observations[(dtype, rank)][index].extend(
                        (value.astype(np.float64) ** 2).sum(-1) / rank
                    )
    if sum(row["sample_regions"] * 4 * 3 * len(ranks) for row in operators) != len(
        report["rows"]
    ):
        raise ValueError("operator records do not cover the declared table")
    b, c = np.array(base_errors), np.array(f4_errors)
    bv, cv = np.array(base_vectors), np.array(f4_vectors)
    oracle = [oracle_switch(b, c, bv, cv, limit) for limit in LIMITS]
    policy_rows = []
    for (dtype, rank), (estimated_f2, estimated_f4) in observations.items():
        eb, ec = np.array(estimated_f2), np.array(estimated_f4)
        for limit in LIMITS:
            selected = (cv < bv) & (ec <= limit * eb)
            violated = selected & (c > limit * b)
            policy_rows.append(
                {
                    "coefficient_dtype": dtype,
                    "rank": rank,
                    "estimated_sse_multiplier_limit": limit,
                    "selected_regions": int(selected.sum()),
                    "local_actual_sse_violations": int(violated.sum()),
                    "saved_vectors_before_observer_cost": int(
                        np.where(selected, bv - cv, 0).sum()
                    ),
                    "selected_sample_sse": float(np.where(selected, c, b).sum()),
                    "observer_linear_multiplications": linear_work[rank],
                    "observer_max_coefficient_bytes": max_metadata[rank]
                    * DTYPE_BYTES[dtype],
                    "controller_confidence_guarantee": False,
                }
            )
    statistics = []
    for dtype in DTYPE_BYTES:
        for rank in ranks:
            rows = [
                row
                for row in report["rows"]
                if row["coefficient_dtype"] == dtype and row["rank"] == rank
            ]
            ratios = [
                row["estimated_error_squared"] / row["output_error_squared"]
                for row in rows
            ]
            discrepancy = [
                np.sqrt(
                    row["observation_arithmetic_error_squared"]
                    / (rank * row["output_error_squared"])
                )
                for row in rows
            ]
            statistics.append(
                {
                    "coefficient_dtype": dtype,
                    "rank": rank,
                    "estimate_to_actual_sse_quantiles": quantiles(ratios),
                    "projection_discrepancy_to_error_norm_quantiles": quantiles(
                        discrepancy
                    ),
                }
            )
    summary = {
        "schema": 1,
        "status": "pass",
        "campaign_report_sha256": digest(report_path),
        "auditor_sha256": {
            name: digest(ROOT / "scripts" / name)
            for name in (Path(__file__).name, "winograd_selection_audit.py")
        },
        "source_commit": report["experiments"]["commit"],
        "operators_checked": len(operators),
        "metric_rows_checked": len(report["rows"]),
        "candidate_region_outputs_checked": len(b) * 6,
        "quantile_probabilities": [0, 0.1, 0.5, 0.9, 1],
        "oracle": oracle,
        "operators": operators,
        "observer_statistics": statistics,
        "limitations": [
            "Independently recomputes saved-output SSEs, projections, observation metrics and operation/storage fields; does not reexecute candidate products or rebuild prepared observer coefficients",
            "Native-output equality is the execution report's assertion, not an independently replayed full graph here",
            "Samples are equally weighted, deterministic regions from reused native inputs; shape-expanded estimates are deliberately omitted",
            "Oracle sees actual errors for free; estimated policies use both F2/F4 linear observations and have no confidence guarantee",
            "Linear-work counts omit transforms, residual formation, norm calculation, coefficient traffic, buffering and control; no hardware timing or energy result",
            "SSE sums across layers are diagnostics, not final-network or generative-quality bounds",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "layer-oracles.csv", layer_oracles)
    write_table(output / "estimated-policies.csv", policy_rows)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = generate(args.campaign, args.output)
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "status",
                    "operators_checked",
                    "metric_rows_checked",
                    "oracle",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
