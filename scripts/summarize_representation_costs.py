"""Reproducible witness selectors and explicitly partial cost sensitivities.

The selectors minimize counts, not physical energy. Two-edge coefficients omit
all frontend, MAC, local-memory and programming costs; they are diagnostic slices.
Recorded raw reciprocal evidence prevents treating prototype scalar divisions
as a mandatory hardware implementation.
"""

import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]
GM_ACTIONS = (
    "gm_raw_read_bytes",
    "gm_weight_code_read_bytes",
    "gm_weight_step_read_bytes",
    "gm_transform_code_write_bytes",
    "gm_transform_step_write_bytes",
    "gm_transform_code_read_bytes",
    "gm_transform_step_read_bytes",
)


def general_bytes(actions):
    return sum(actions[name] for name in GM_ACTIONS)


def io_bytes(actions):
    return actions["array_lhs_payload_bytes"] + actions["array_result_payload_bytes"]


def sensitivity(raw, producer):
    first, second = producer["actions"], producer["two_part_actions"]
    reference = raw["actions"]
    assert io_bytes(reference) == io_bytes(first)
    delta = general_bytes(reference) - general_bytes(first)
    slope = io_bytes(second) - io_bytes(first)
    ratio = Fraction(slope, delta) if delta > 0 else None
    return dict(
        raw_minus_producer_general_bytes=delta,
        raw_minus_producer_program_bytes=reference["array_program_code_bytes"]
        - first["array_program_code_bytes"],
        extra_array_port_bytes_per_added_part=slope,
        two_edge_gm_to_port_ratio_at_two_parts=(
            dict(
                numerator=ratio.numerator,
                denominator=ratio.denominator,
                decimal=float(ratio),
            )
            if ratio
            else None
        ),
        equation="q*port_slope < (e_GM/e_port)*delta_GM + (e_program/e_port)*delta_program",
        scope="Only three byte edges. Other operations/storage omitted, so this is not a necessary/sufficient total-energy condition.",
    )


def score(row, selector):
    a = row["actions"]
    gm, contexts = general_bytes(a), a["array_context_activations"]
    return ((contexts, gm) if selector == "program-first" else (gm, contexts)) + (
        a["weight_cache_tag_writes"],
    )


def candidates(source, key, line, stage):
    raw = [
        (dict(raw=i), row)
        for i, row in enumerate(source["raw_controls"])
        if row["shape_key"] == key
        and row["line_bytes"] == line
        and row["policy"]["weights"] == "padded"
    ]
    producer, transformed = [], []
    for i, profile in enumerate(source["profiles"]):
        if (
            profile["shape_key"] != key
            or profile["line_bytes"] != line
            or profile["policy"]["weights"] != "padded"
        ):
            continue
        is_producer = profile["representation"] == "producer-local-recode"
        if not is_producer:
            if (
                profile["policy"]["storage"] != "argument"
                and profile["available_general_stage_budget"] != stage
            ):
                continue
        target = producer if is_producer else transformed
        target.extend(
            (dict(profile=i, row=j), row) for j, row in enumerate(profile["frontier"])
        )
    assert raw and producer and transformed
    return raw, producer, transformed


def witness(identity, row, source):
    if "raw" in identity:
        profile = row
    else:
        profile = source["profiles"][identity["profile"]]
    result = dict(
        reference=identity,
        policy=profile["policy"],
        tile_windows=row["tile_windows"],
        cohorts=row["cohorts"],
        cache_slots=row["cache_slots"],
        weight_fetches=row["weight_fetches"],
        general_bytes=general_bytes(row["actions"]),
        array_program_bytes=row["actions"]["array_program_code_bytes"],
        array_contexts=row["actions"]["array_context_activations"],
        array_port_bytes=io_bytes(row["actions"]),
        argument_reserved_bytes=row["argument_reserved_bytes"],
        result_reserved_bytes=row["result_reserved_bytes"],
        post_scale_rows=row["actions"]["post_scale_rows"],
        prototype_encoding_divisions=row["actions"]["post_fp32_division_values"],
        source_encoding_values=row["actions"]["source_encoding_values"],
    )
    if "two_part_actions" in row:
        result["two_part_array_port_bytes"] = io_bytes(row["two_part_actions"])
    if "general_stage_reserved_bytes" in row:
        result["general_stage_reserved_bytes"] = row["general_stage_reserved_bytes"]
    return result


def reciprocal_evidence(source):
    raw_record = source["inputs"]["raw_schedules"]
    raw_path = ROOT / raw_record["report"]
    assert digest(raw_path) == raw_record["sha256"]
    raw = json.loads(raw_path.read_text())
    path = ROOT / raw["source_report"]
    assert digest(path) == raw["source_report_sha256"]
    numerical = json.loads(path.read_text())
    checks = [
        row
        for row in numerical["pooled"]
        if row["key"] in ("legacy/scatter", "legacy-reciprocal/scatter")
    ]
    assert len(checks) == 4
    return dict(
        report=str(path.relative_to(ROOT)),
        sha256=digest(path),
        rows=[
            {
                key: row[key]
                for key in (
                    "capture",
                    "key",
                    "relative_l2",
                    "changed_codes_from_division",
                )
            }
            for row in checks
        ],
        interpretation="Existing legacy-order sampled operator control, not exact code identity or a new complete-network quality result. A reciprocal/multiply hardware quantizer requires its own cost/rounding contract.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "audit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    source, audit = [json.loads(p.read_text()) for p in (args.source, args.audit)]
    assert source["status"] == audit["status"] == "complete"
    assert audit["source_report_sha256"] == digest(args.source)
    assert audit["frontier_points_checked"] == source["frontier_points"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for key in dict.fromkeys(p["shape_key"] for p in source["profiles"]):
        for line, stage, selector in product(
            (0, 131072),
            (0, 4 * 1024**2, 64 * 1024**2),
            ("program-first", "general-first"),
        ):
            groups = candidates(source, key, line, stage)
            chosen = [
                min(group, key=lambda pair: score(pair[1], selector))
                for group in groups
            ]
            records.append(
                dict(
                    shape_key=key,
                    line_bytes=line,
                    available_stage_bytes=stage,
                    selector=selector,
                    witnesses={
                        name: witness(identity, row, source)
                        for name, (identity, row) in zip(
                            ("raw", "producer", "transformed"), chosen, strict=True
                        )
                    },
                    sensitivity=sensitivity(chosen[0][1], chosen[1][1]),
                )
            )
    save_report(
        output / "report.json",
        dict(
            status="complete",
            **provenance,
            source_report=str(args.source.resolve().relative_to(ROOT)),
            source_report_sha256=digest(args.source),
            audit_report=str(args.audit.resolve().relative_to(ROOT)),
            audit_report_sha256=digest(args.audit),
            cases=records,
            reciprocal_raw_control=reciprocal_evidence(source),
            limitations=[
                "Padded-weight illustrative selectors, not physical energy optima; complete alternative contracts remain in parent inventories.",
                "Dense one/two-part conditional producer work; no sampled digit rate is extrapolated to full images.",
                "Argument transform caches include an explicit column copy. Direct destination filling could remove it and change capacities, so that stronger variant remains open.",
                "General staging is an available subset after other live data, not a full64MiB graph feasibility result.",
            ],
        ),
    )
    print(f"selected {len(records)} declared count comparisons", flush=True)


if __name__ == "__main__":
    main()
