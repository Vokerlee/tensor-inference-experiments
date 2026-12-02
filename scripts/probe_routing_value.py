#!/usr/bin/env python3
"""Evaluate frozen routing choices against within-operator same-count controls."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import subprocess

import numpy as np

from array_evidence_audit import digest
from routing_control_statistics import matched_choices
from routing_value_inputs import MARGINS, ROOT, integer_inputs, paired_inputs


SOURCES = (
    "probe_routing_value.py",
    "routing_value_inputs.py",
    "routing_control_statistics.py",
    "array_evidence_audit.py",
    "campaign_source_audit.py",
)


def policy_seed(seed, label):
    return (
        seed + int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little")
    ) % (1 << 64)


def policies(parent, data, estimates, integer):
    result = []
    for row in parent["policies"]:
        label = "legacy-" + row["mask"]
        data[label] = data[row["mask"]].copy()
        result.append(
            dict(
                label=label,
                origin="paired-parent",
                rank=row["rank"],
                format=row["format"],
                margin=row["estimated_ratio_limit"],
                parent_mask=row["mask"],
            )
        )
    if integer is not None:
        for format in integer["formats"]:
            for family in ("f2", "sfc46"):
                data["estimated_" + family + "_" + format] = np.concatenate(
                    [
                        estimates[op["operator"], family, format]
                        for op in parent["operators"]
                    ]
                )
            pb, pc = (
                data["estimated_" + name + "_" + format] for name in ("f2", "sfc46")
            )
            for index, margin in enumerate(MARGINS):
                label = f"integer-{format}-margin{index}"
                data[label] = (
                    data["wide"]
                    & (data["candidate_vectors"] < data["baseline_vectors"])
                    & np.isfinite(pb)
                    & np.isfinite(pc)
                    & (pb >= 0)
                    & (pc >= 0)
                    & (pc <= margin * pb)
                )
                result.append(
                    dict(
                        label=label,
                        origin="integer-observer",
                        rank=1,
                        format=format,
                        margin=margin,
                    )
                )
    return result


def generate(
    campaign,
    parent_audit,
    output,
    *,
    integer_campaign=None,
    integer_audit=None,
    trials=4096,
    seed=7462,
):
    if type(trials) is not int or trials < 1 or type(seed) is not int or seed < 0:
        raise ValueError("positive trial count and nonnegative seed required")
    if (integer_campaign is None) != (integer_audit is None):
        raise ValueError(
            "integer campaign and matching audit must be supplied together"
        )
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("committed clean sources required")
    campaign, parent_audit, output = Path(campaign), Path(parent_audit), Path(output)
    parent, data, offsets = paired_inputs(campaign, parent_audit)
    integer, estimates, sources = None, {}, []
    if integer_campaign is not None:
        integer, estimates, sources = integer_inputs(
            integer_campaign, integer_audit, campaign, parent
        )
    selected = policies(parent, data, estimates, integer)
    report = dict(
        schema=1,
        kind="frozen-routing-value-controls",
        status="running",
        experiments=dict(
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            dirty=False,
        ),
        source_sha256={name: digest(ROOT / "scripts" / name) for name in SOURCES},
        parent_report_sha256=digest(campaign / "report.json"),
        parent_audit_sha256=digest(parent_audit),
        integer_source_rows=sources,
        numpy=np.__version__,
        settings=dict(
            trials=trials,
            seed=seed,
            integer_margins=list(MARGINS),
            integer_formats=integer["formats"] if integer is not None else [],
        ),
        operators=[
            dict(
                operator=op["operator"],
                layer=op["layer"],
                narrow_control=op["narrow_control"],
                first=int(first),
                last=int(last),
            )
            for op, first, last in zip(parent["operators"], offsets[:-1], offsets[1:])
        ],
        policies=[],
        limitations=[
            "Frozen local error labels, not modified full-graph errors, task quality or population significance",
            "Per-operator candidate counts match nominal dense work only; sparse issued work, traffic and observer overhead are not matched",
            "Integer plane energies are pre-existing FP32 states; aggregation uses current CPU Torch, not a byte replay of full-graph GPU decisions",
            "True-error best same-count assignment is an offline evaluation bound, never a selector input",
            "Empirical zero tail count is not zero probability; all inherited settings are retained, not an independent holdout",
        ],
    )
    if integer is not None:
        report.update(
            integer_report_sha256=digest(Path(integer_campaign) / "report.json"),
            integer_audit_sha256=digest(Path(integer_audit)),
            torch=version("torch"),
        )
    output.mkdir(parents=True, exist_ok=False)

    def save():
        (output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )

    save()
    try:
        for policy in selected:
            mask = data[policy["label"]]
            summary, draws, strata = matched_choices(
                data["baseline_error_squared"],
                data["candidate_error_squared"],
                mask,
                offsets,
                trials=trials,
                seed=policy_seed(seed, policy["label"]),
            )
            data["random_sse_" + policy["label"]] = draws
            nominal = int(
                np.where(
                    mask, data["candidate_vectors"], data["baseline_vectors"]
                ).sum()
            )
            report["policies"].append(
                {
                    **policy,
                    **summary,
                    "accepted_regions": int(mask.sum()),
                    "nominal_dense_vectors": nominal,
                    "strata": strata,
                }
            )
        data["offsets"] = offsets
        path = output / "arrays.npz"
        np.savez_compressed(path, **data)
        report.update(status="complete", arrays=path.name, arrays_sha256=digest(path))
    except Exception as error:
        report.update(status="failed", failure=f"{type(error).__name__}: {error}")
        save()
        raise
    save()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--parent-audit", type=Path, required=True)
    parser.add_argument("--integer-campaign", type=Path)
    parser.add_argument("--integer-audit", type=Path)
    parser.add_argument("--trials", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=7462)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = generate(
        args.campaign,
        args.parent_audit,
        args.output,
        integer_campaign=args.integer_campaign,
        integer_audit=args.integer_audit,
        trials=args.trials,
        seed=args.seed,
    )
    for row in report["policies"]:
        if row["rank"] == 1 and row["margin"] == 1:
            print(
                row["label"],
                json.dumps(
                    {
                        key: row[key]
                        for key in (
                            "accepted_regions",
                            "actual_sse",
                            "matched_expected_sse",
                            "sse_advantage_over_matched_expectation",
                            "best_same_count_sse",
                        )
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
