#!/usr/bin/env python3
"""Independently verify frozen routing controls, source binding and all draws.

Uses NumPy only. Does not import the producer's input, policy or statistics
implementation. Existing parent audits bind local error labels and integer
states; their generation and full receiving products are not repeated here.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest, write_table
from campaign_source_audit import verify_source
from paired_observer_policy_audit import match_fields
from routing_value_audit import audit_common_energy, audit_statistics


ROOT = Path(__file__).resolve().parents[1]
MARGINS = (0.75, 0.9, 1, 1.25, 2)


def arrays(directory, name, sha):
    relative = Path(name)
    path = (directory / relative).resolve()
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or not path.is_relative_to(directory.resolve())
    ):
        raise ValueError("contained evidence path required")
    if digest(path) != sha:
        raise ValueError("evidence container changed")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def parent_report(directory, audit_path, kind):
    report = json.loads((directory / "report.json").read_text())
    audit = json.loads(audit_path.read_text())
    verify_source(report, ROOT)
    match_fields(
        audit,
        dict(
            status="pass",
            campaign_report_sha256=digest(directory / "report.json"),
            source_commit=report["experiments"]["commit"],
        ),
        "matching parent audit required",
    )
    if report["kind"] != kind:
        raise ValueError("parent kind differs")
    return report


def same(actual, expected, message):
    if (
        actual.dtype != expected.dtype
        or actual.shape != expected.shape
        or actual.tobytes() != expected.tobytes()
    ):
        raise ValueError(message)


def generate(
    campaign, parent, parent_audit, output, *, integer_campaign=None, integer_audit=None
):
    campaign, parent, parent_audit, output = map(
        Path, (campaign, parent, parent_audit, output)
    )
    report = json.loads((campaign / "report.json").read_text())
    source = verify_source(report, ROOT)
    if report["kind"] != "frozen-routing-value-controls":
        raise ValueError("routing control kind differs")
    original = parent_report(parent, parent_audit, "paired-error-observer-probe")
    match_fields(
        report,
        dict(
            parent_report_sha256=digest(parent / "report.json"),
            parent_audit_sha256=digest(parent_audit),
        ),
        "parent input/audit binding differs",
    )
    data = arrays(campaign, report["arrays"], report["arrays_sha256"])
    raw = arrays(
        parent,
        original["policy_arrays"]["arrays"],
        original["policy_arrays"]["arrays_sha256"],
    )
    for key, value in raw.items():
        same(data[key], value, "parent labels/policies differ")
    offsets = np.cumsum(
        [0, *[op["families"][0]["regions"] for op in original["operators"]]]
    )
    same(data["offsets"], offsets, "region boundaries differ")
    operators = [
        dict(
            operator=op["operator"],
            layer=op["layer"],
            narrow_control=op["narrow_control"],
            first=int(first),
            last=int(last),
        )
        for op, first, last in zip(original["operators"], offsets[:-1], offsets[1:])
    ]
    if report["operators"] != operators:
        raise ValueError("complete ordered strata required")
    expected = []
    for row in original["policies"]:
        label = "legacy-" + row["mask"]
        same(data[label], raw[row["mask"]], "inherited mask differs")
        expected.append(
            dict(
                label=label,
                origin="paired-parent",
                rank=row["rank"],
                format=row["format"],
                margin=row["estimated_ratio_limit"],
                parent_mask=row["mask"],
            )
        )
    settings = report["settings"]
    if (
        type(settings["trials"]) is not int
        or settings["trials"] < 1
        or type(settings["seed"]) is not int
        or settings["seed"] < 0
    ):
        raise ValueError("valid trial count and seed required")
    if settings["integer_margins"] != list(MARGINS):
        raise ValueError("integer margin grid differs")
    checked_sources = []
    integer = None
    if "integer_report_sha256" in report:
        if integer_campaign is None or integer_audit is None:
            raise ValueError("integer dependencies required")
        integer_campaign, integer_audit = Path(integer_campaign), Path(integer_audit)
        integer = parent_report(
            integer_campaign, integer_audit, "integer-observer-gating-probe"
        )
        match_fields(
            report,
            dict(
                integer_report_sha256=digest(integer_campaign / "report.json"),
                integer_audit_sha256=digest(integer_audit),
            ),
            "integer dependency binding differs",
        )
        if integer["parent_report_sha256"] != digest(parent / "report.json"):
            raise ValueError("integer parent differs")
        if settings["integer_formats"] != integer["formats"]:
            raise ValueError("integer format grid differs")
        expected_order = [
            (op["operator"], family["family"], format)
            for op in original["operators"]
            for family in op["families"]
            for format in integer["formats"]
        ]
        if [
            (r["operator"], r["family"], r["format"]) for r in integer["rows"]
        ] != expected_order:
            raise ValueError("complete integer source rows required")
        rows = {(r["operator"], r["family"], r["format"]): r for r in integer["rows"]}
        for op, first, last in zip(original["operators"], offsets[:-1], offsets[1:]):
            for family in op["families"]:
                name = family["family"]
                number = op["operator"]
                ip = f"operator{number:03d}/" + family["arrays"]
                inputs = arrays(parent, ip, family["arrays_sha256"])
                for format in integer["formats"]:
                    row = rows[number, name, format]
                    energy = arrays(
                        integer_campaign, row["arrays"], row["arrays_sha256"]
                    )["energy"]
                    saved = data["estimated_" + name + "_" + format][first:last]
                    audit_common_energy(
                        energy,
                        inputs["inverse_energy"],
                        family["regions"],
                        family["subtiles"],
                        saved,
                    )
                    checked_sources.append(
                        dict(
                            operator=number,
                            family=name,
                            format=format,
                            arrays=row["arrays"],
                            arrays_sha256=row["arrays_sha256"],
                            inverse_arrays=ip,
                            inverse_arrays_sha256=family["arrays_sha256"],
                        )
                    )
        for format in integer["formats"]:
            pb, pc = (
                data["estimated_" + family + "_" + format] for family in ("f2", "sfc46")
            )
            for index, margin in enumerate(MARGINS):
                label = f"integer-{format}-margin{index}"
                take = (
                    raw["wide"]
                    & (raw["candidate_vectors"] < raw["baseline_vectors"])
                    & np.isfinite(pb)
                    & np.isfinite(pc)
                    & (pb >= 0)
                    & (pc >= 0)
                    & (pc <= margin * pb)
                )
                same(data[label], take, "integer live-estimate decision differs")
                expected.append(
                    dict(
                        label=label,
                        origin="integer-observer",
                        rank=1,
                        format=format,
                        margin=margin,
                    )
                )
    elif (
        settings["integer_formats"]
        or integer_campaign is not None
        or integer_audit is not None
    ):
        raise ValueError("unexpected integer dependency")
    if checked_sources != report["integer_source_rows"]:
        raise ValueError("integer source binding differs")
    if len(expected) != len(report["policies"]):
        raise ValueError("complete policy list required")
    checked = []
    expected_keys = set(raw) | {"offsets"}
    for actual, metadata in zip(report["policies"], expected):
        match_fields(actual, metadata, "ordered policy metadata differs")
        label = metadata["label"]
        take = data[label]
        if (
            take.dtype != np.bool_
            or take.shape != raw["wide"].shape
            or (take & ~raw["wide"]).any()
        ):
            raise ValueError("complete scoped boolean policy required")
        for first, last, op in zip(offsets[:-1], offsets[1:], original["operators"]):
            for key in ("baseline", "candidate"):
                if not np.all(
                    raw[key + "_vectors"][first:last] == op[key + "_vectors_per_region"]
                ):
                    raise ValueError("nonconstant stratum dense work")
        seed = (
            settings["seed"]
            + int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little")
        ) % (1 << 64)
        nominal = int(
            np.where(take, raw["candidate_vectors"], raw["baseline_vectors"]).sum()
        )
        match_fields(
            actual,
            dict(
                seed=seed,
                trials=settings["trials"],
                accepted_regions=int(take.sum()),
                nominal_dense_vectors=nominal,
            ),
            "conditional seed/count/work differs",
        )
        stats = audit_statistics(
            raw["baseline_error_squared"],
            raw["candidate_error_squared"],
            take,
            offsets,
            actual,
            data["random_sse_" + label],
        )
        checked.append(
            {
                **metadata,
                **stats,
                "accepted_regions": int(take.sum()),
                "nominal_dense_vectors": nominal,
            }
        )
        expected_keys |= {label, "random_sse_" + label}
    if integer is not None:
        expected_keys |= {
            "estimated_" + family + "_" + format
            for family in ("f2", "sfc46")
            for format in integer["formats"]
        }
    if set(data) != expected_keys:
        raise ValueError("unexpected or missing evidence arrays")
    summary = dict(
        status="pass",
        campaign_report_sha256=digest(campaign / "report.json"),
        source_commit=source,
        policies_checked=len(checked),
        conditional_draws_checked=len(checked) * settings["trials"],
        operator_policy_strata_checked=len(checked) * len(operators),
        integer_aggregations_checked=len(checked_sources),
        policies=checked,
        auditor_sha256={
            name: digest(ROOT / "scripts" / name)
            for name in (
                "report_routing_value.py",
                "routing_value_audit.py",
                "array_evidence_audit.py",
                "campaign_source_audit.py",
                "paired_observer_policy_audit.py",
            )
        },
        limitations=[
            "Parent audits and hashes bind frozen labels and integer states; receiving products and factor preparation are not regenerated",
            "FP32 plane aggregation is checked against an explicit nonnegative forward-error envelope, not GPU byte replay",
            "Conditional assignments preserve layer choice counts and nominal dense work; sparse work, hardware energy and task quality are not inferred",
            "Sorted-key Monte Carlo replay is independent of the producer partial partition; empirical tail counts are not population probabilities",
        ],
    )
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "policies.csv", checked)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "parent", "parent-audit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--integer-campaign", type=Path)
    parser.add_argument("--integer-audit", type=Path)
    args = parser.parse_args()
    result = generate(
        args.campaign,
        args.parent,
        args.parent_audit,
        args.output,
        integer_campaign=args.integer_campaign,
        integer_audit=args.integer_audit,
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "policies_checked",
                    "conditional_draws_checked",
                    "operator_policy_strata_checked",
                    "integer_aggregations_checked",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
