"""Independent coverage, INT8 issue, observer and complex-state accounting.

No transform, quantizer, decoder or product implementation is imported. The
recorded support is evidence about issued rows, not proof of numerical codes.
All three real products of each non-real orbit pay separate fixed returns.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from audit_joint_column_storage import check as check_joint_plan
from experiment_evidence import save_report, source_provenance
from statistical_jsonl import lines

ROOT = Path(__file__).resolve().parents[1]
# Independently enumerate the conjugacy classes of 0, 1, -1, i, -i, infinity.
CONJUGATE = (0, 1, 2, 4, 3, 5)
ORBITS = tuple(
    (i, j, 1 if (i, j) == (CONJUGATE[i], CONJUGATE[j]) else 3)
    for i in range(6)
    for j in range(6)
    if (i, j) <= (CONJUGATE[i], CONJUGATE[j])
)
GUARDS = ("fixed-half", "sum-aware")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def packed_modes(group, k, r, enabled):
    """Independent static admission; never import the receiver or its selector.

    Shapes/support audit storage and issue declarations. A fingerprint alone
    cannot prove its underlying values; numerical/grid proofs remain separate.
    """
    require(
        group.get("product_layout") == ("packed-components-v1" if enabled else None),
        "matching declared physical product layout required",
    )
    selected = []
    for index, (source, (_, _, pieces)) in enumerate(zip(group["orbits"], ORBITS)):
        if not enabled:
            require(
                not {"product_layout", "physical_k", "physical_codes"} & source.keys(),
                "undeclared packed source evidence",
            )
            require(
                all(
                    not {"product_layout", "logical_weight_support"}
                    & panel["orbits"][index].keys()
                    for panel in group["panels"]
                ),
                "undeclared packed prepared evidence",
            )
            selected.append(False)
            continue
        logical = [
            panel["orbits"][index].get("logical_weight_support")
            for panel in group["panels"]
        ]
        require(
            all(
                np.asarray(row).dtype == bool and np.asarray(row).shape == (pieces,)
                for row in logical
            ),
            "typed complete logical prepared support required",
        )
        use = pieces == 3 and k <= 128 and all(all(row) for row in logical)
        require(
            source.get("product_layout")
            == ("packed-components" if use else "karatsuba")
            and source.get("physical_k") == k * (2 if use else 1),
            "whole-N static physical source admission differs",
        )
        if use:
            identity = source.get("physical_codes", {})
            require(
                identity.get("shape") == [r, 2 * k]
                and identity.get("dtype") == "|i1"
                and isinstance(identity.get("sha256"), str)
                and len(identity["sha256"]) == 64
                and all(c in "0123456789abcdef" for c in identity["sha256"]),
                "one typed shared 2K source identity required",
            )
            support = np.asarray(source["code_support"])
            require(
                support.dtype == bool
                and support.shape == (3, r)
                and np.all(support.sum(axis=0) >= 2 * np.any(support[:2], axis=0)),
                "packed support must be consistent with logical three-form codes",
            )
        else:
            require(
                "physical_codes" not in source, "no duplicate packed source on fallback"
            )
        for panel, original in zip(group["panels"], logical, strict=True):
            orbit = panel["orbits"][index]
            require(
                orbit.get("product_layout") == source["product_layout"]
                and orbit["weight_support"] == ([True, True] if use else original),
                "exclusive physical prepared family differs",
            )
        selected.append(use)
    return selected


def audit(path):
    with lines(path) as stream:
        report = json.load(stream)
    require(report["status"] == "complete", "complete campaign required")
    headers = path.parent / report["headers"]
    require(digest(headers) == report["headers_sha256"], "header hash changed")
    cases = {case["case"]: case for case in report["cases"]}
    require(len(cases) == len(report["cases"]), "unique cases required")
    chosen = {key: case for key, case in cases.items() if "coherent46_guards" in case}
    require(bool(chosen), "coherent comparison required")
    batch = report["settings"]["regions_per_batch"]
    require(type(batch) is int and 1 <= batch <= 16, "bounded cohort required")
    expected, seen, totals, calls, batches = set(), set(), {}, {}, {}
    selected_groups = {}
    for label, case in chosen.items():
        require(case["status"] == "complete", "complete cases required")
        require(
            case.get("complex_product_layout") in (None, "packed-components-v1")
            and not (
                case.get("complex_product_layout")
                and case.get("complex_product_reconstruction")
            ),
            "known compatible physical complex product layout required",
        )
        require(
            case.get("complex_product_reconstruction") in (None, "equal-coded-rows"),
            "known complex reconstruction declaration required",
        )
        sign = case.get("complex_karatsuba_sign", 1)
        require(
            type(sign) is int
            and sign in (-1, 1)
            and not (sign == -1 and case.get("complex_product_reconstruction")),
            "declared compatible Karatsuba sign required",
        )
        guards = case["coherent46_guards"]
        require(set(guards) == {"source", "weight"}, "both declared guards required")
        require(all(v in GUARDS for v in guards.values()), "known guards required")
        calls[label] = {call["layer"]: call for call in case["calls"]}
        require(len(calls[label]) == len(case["calls"]), "unique layers required")
        totals[label] = {}
        for layer, call in calls[label].items():
            h, w = call["input_shape"][-2:]
            require(h > 0 and w > 0 and h % 4 == w % 4 == 0, "aligned image required")
            if "cohort_contract" in case:
                plan = call.get("cohort_plan")
                require(isinstance(plan, dict), "executed cohort plan required")
                check_joint_plan(plan)
                require(
                    plan["settings"] == case["cohort_contract"]
                    and plan["geometry"]
                    == dict(
                        channels=call["input_shape"][1],
                        outputs=call["output_shape"][1],
                        regions=h * w // 16,
                    )
                    and case.get("coordinate_inverse_layout")
                    == plan["settings"].get("inverse_layout", "ordered-column-rows")
                    and case.get("coordinate_state_format")
                    == plan["settings"]["format"],
                    "joint plan must match current geometry and receiver",
                )
                current_batch = plan["regions_per_batch"]
            else:
                require("cohort_plan" not in call, "undeclared runtime cohort plan")
                current_batch = batch
            batches[label, layer] = current_batch
            expected.update(
                (label, layer, start) for start in range(0, h * w // 16, current_batch)
            )
            totals[label][layer] = dict(
                array_vectors=0,
                valid_macs=0,
                valid_lhs_bytes=0,
                weight_payload_bytes=0,
                weight_contexts=0,
            )
            if case.get("complex_product_reconstruction"):
                totals[label][layer].update(
                    equality_candidate_rows=0,
                    elided_third_vectors=0,
                    recombination_saved_scalar_additions=0,
                )
    with gzip.open(headers, "rt") as stream:
        for line in stream:
            record = json.loads(line)
            label = record["case"]
            if label not in chosen:
                continue
            layer, start = record["layer"], record["batch_start"]
            visit = label, layer, start
            require(
                visit in expected and visit not in seen,
                "unique complete region required",
            )
            seen.add(visit)
            call = calls[label][layer]
            current_batch = batches[label, layer]
            if "cohort_plan" in call:
                require(
                    record.get("cohort_plan") == call["cohort_plan"],
                    "dispatch cohort plan differs",
                )
            else:
                require("cohort_plan" not in record, "unexpected dispatch cohort plan")
            _, channels, h, w = call["input_shape"]
            outputs = call["output_shape"][1]
            locations = [[y, x] for y in range(0, h, 4) for x in range(0, w, 4)]
            require(
                record["locations_yx"] == locations[start : start + current_batch],
                "region geometry differs",
            )
            r = len(record["locations_yx"])
            groups = record["groups"]
            require(
                [g["channel_start"] for g in groups] == list(range(0, channels, 256)),
                "complete K256 blocks required",
            )
            for group in groups:
                guards = chosen[label]["coherent46_guards"]
                require(
                    type(group.get("karatsuba_sign", 1)) is int
                    and group.get("karatsuba_sign", 1)
                    == chosen[label].get("complex_karatsuba_sign", 1),
                    "matching source and prepared signed form required",
                )
                require(
                    group["source_guard"] == guards["source"]
                    and group["weight_guard"] == guards["weight"],
                    "group guards differ",
                )
                k = min(256, channels - group["channel_start"])
                require(
                    group["source_identity"]["shape"] == [6, 6, r, k],
                    "complex source shape differs",
                )
                require(
                    [o["coordinate"] for o in group["orbits"]]
                    == [[i, j] for i, j, _ in ORBITS],
                    "complete unique source orbits required",
                )
                require(
                    all(
                        [o["coordinate"] for o in p["orbits"]]
                        == [[i, j] for i, j, _ in ORBITS]
                        for p in group["panels"]
                    ),
                    "complete unique prepared orbits required",
                )
                modes = packed_modes(
                    group, k, r, bool(chosen[label].get("complex_product_layout"))
                )
                selection_key = label, layer, group["channel_start"]
                require(
                    selection_key not in selected_groups
                    or selected_groups[selection_key] == modes,
                    "prepared whole-N modes must stay fixed across current cohorts",
                )
                selected_groups[selection_key] = modes
                supports, equality = [], []
                for orbit, (_, _, pieces) in zip(group["orbits"], ORBITS):
                    require(
                        orbit["codes"]["shape"] == [pieces, r, k]
                        and orbit["steps"]["shape"] == [r],
                        "coherent codes or scale shape differs",
                    )
                    support = np.asarray(orbit["code_support"])
                    require(
                        support.dtype == bool and support.shape == (pieces, r),
                        "typed complete source support required",
                    )
                    supports.append(support)
                    enabled = chosen[label].get("complex_product_reconstruction")
                    if enabled and pieces == 3:
                        flags = np.asarray(orbit.get("reconstructed_rows"))
                        require(
                            flags.dtype == bool
                            and flags.shape == (r,)
                            and np.all(~flags | support.all(axis=0)),
                            "typed live reconstruction rows required",
                        )
                        totals[label][layer]["equality_candidate_rows"] += int(
                            flags.sum()
                        )
                    else:
                        require(
                            "reconstructed_rows" not in orbit,
                            "undeclared reconstruction or real-coordinate flag",
                        )
                        flags = np.zeros(r, bool)
                    equality.append(flags)
                require(
                    [p["panel_start"] for p in group["panels"]]
                    == list(range(0, outputs, 128)),
                    "complete N128 panels required",
                )
                for panel in group["panels"]:
                    n = min(128, outputs - panel["panel_start"])
                    require(
                        [o["coordinate"] for o in panel["orbits"]]
                        == [[i, j] for i, j, _ in ORBITS],
                        "complete unique panel orbits required",
                    )
                    for source, flags, orbit, (_, _, pieces), selected in zip(
                        supports, equality, panel["orbits"], ORBITS, modes
                    ):
                        physical_k = 2 * k if selected else k
                        if selected:
                            source = np.repeat(
                                np.any(source[:2], axis=0)[None, :], 2, axis=0
                            )
                            pieces = 2
                        weight = np.asarray(orbit["weight_support"])
                        require(
                            weight.dtype == bool and weight.shape == (pieces,),
                            "typed weight support required",
                        )
                        counts = (source & weight[:, None]).sum(axis=1)
                        if enabled and pieces == 3:
                            skipped = int((source[2] & weight[2] & flags).sum())
                            counts[2] -= skipped
                            total = totals[label][layer]
                            total["elided_third_vectors"] += skipped
                            total["recombination_saved_scalar_additions"] += (
                                int(flags.sum()) * n
                            )
                        require(
                            counts.tolist() == orbit["issued_vectors_by_piece"],
                            "all real product issues must be paid",
                        )
                        count, contexts = int(counts.sum()), int((counts > 0).sum())
                        total = totals[label][layer]
                        total["array_vectors"] += count
                        total["valid_macs"] += count * physical_k * n
                        total["valid_lhs_bytes"] += count * physical_k
                        total["weight_contexts"] += contexts
                        total["weight_payload_bytes"] += contexts * physical_k * n
    require(seen == expected, "all regions required including zero work")
    for label, layers in totals.items():
        extra = int(chosen[label]["coherent46_guards"]["source"] == "sum-aware")
        for layer, count in layers.items():
            call = calls[label][layer]
            work = call["work"]
            for key, field in (
                ("array_vectors", "issued_vectors"),
                ("array_vectors", "fixed_return_vectors"),
                ("valid_macs", "valid_macs"),
                ("valid_lhs_bytes", "valid_lhs_bytes"),
                ("weight_contexts", "weight_contexts"),
                ("weight_payload_bytes", "programmed_weight_payload_bytes"),
            ):
                require(
                    count[key] == work[field], "independent issue/work totals differ"
                )
            _, c, h, w = call["input_shape"]
            n = call["output_shape"][1]
            r, groups = h * w // 16, (c + 255) // 256
            peak_r, peak_n = min(batches[label, layer], r), min(128, n)
            sizes = dict(
                peak_complex_coordinate_bytes=36 * peak_r * peak_n * 8,
                peak_complex_spatial_bytes=16 * peak_r * peak_n * 8,
                retained_plane_bytes=52 * peak_r * peak_n * 8,
                peak_inverse_intermediate_bytes=24 * peak_r * peak_n * 8,
                peak_transformed_source_bytes=36 * peak_r * c * 8,
                peak_encoded_source_bytes=46 * peak_r * c + 26 * peak_r * groups * 4,
                prepared_bank_payload_bytes=46 * c * n + 26 * groups * n * 4,
                peak_oracle_raw_dot_bytes=3 * peak_r * peak_n * 4,
            )
            modes = [
                (min(256, c - first), flags)
                for (name, current, first), flags in selected_groups.items()
                if (name, current) == (label, layer)
            ]
            selected_count = sum(sum(flags) for _, flags in modes)
            selected_channels = sum(k * sum(flags) for k, flags in modes)
            if chosen[label].get("complex_product_layout"):
                sizes["peak_encoded_source_bytes"] -= peak_r * selected_channels
                sizes["prepared_bank_payload_bytes"] += n * selected_channels
                sizes["peak_source_packing_transient_bytes"] = (
                    5 * peak_r * max((k for k, flags in modes if any(flags)), default=0)
                )
                # All orbits are executed even if their source rows are zero.
                raw_pieces = 2 if selected_count == 10 * groups else 3
                sizes["peak_oracle_raw_dot_bytes"] = raw_pieces * peak_r * peak_n * 4
            layout = chosen[label].get("coordinate_inverse_layout")
            rowwise = layout == "ordered-column-rows"
            ordered = layout in ("ordered-column", "ordered-column-rows")
            packed = layout in (
                "packed-column",
                "ordered-column",
                "ordered-column-rows",
            )
            if packed:
                fmt = chosen[label].get("coordinate_state_format")
                require(
                    fmt in ("fp32", "fp16", "bf16"),
                    "declared packed state format required",
                )
                width = 4 if fmt == "fp32" else 2
                planes = 12 if ordered else 36
                owned = planes * width + 4 + (4 if fmt == "bf16" else 0)
                if ordered:
                    require(
                        chosen[label].get("consumer_execution_order")
                        == "panel,column,K,orbit,piece,row"
                        and chosen[label].get("consumer_column_order")
                        == [0, 1, 2, 3, 5],
                        "declared ordered column execution required",
                    )
                if rowwise:
                    require(
                        chosen[label].get("inverse_region_order")
                        == "one-row-at-a-time",
                        "declared single-row inverse required",
                    )
                sizes.update(
                    peak_complex_coordinate_bytes=0,
                    peak_complex_spatial_bytes=0,
                    peak_inverse_intermediate_bytes=0,
                    peak_coordinate_accumulator_bytes=planes * width * peak_r * peak_n,
                    peak_coordinate_owned_bytes=owned * peak_r * peak_n,
                    peak_inverse_column_bytes=(0 if ordered else 48) * peak_r * peak_n,
                    peak_inverse_vertical_bytes=(32 if ordered else 96)
                    * (1 if rowwise else peak_r)
                    * peak_n,
                    peak_internal_result_workspace_bytes=((owned + 64) * peak_r + 32)
                    * peak_n
                    if rowwise
                    else (owned + (96 if ordered else 160)) * peak_r * peak_n,
                    retained_plane_bytes=(planes * width + 64) * peak_r * peak_n,
                )
            else:
                require(
                    "coordinate_state_format" not in chosen[label]
                    and "coordinate_inverse_layout" not in chosen[label],
                    "unsupported state or inverse declaration",
                )
            require(
                all(work[k] == v for k, v in sizes.items()),
                "materialized complex state or code/scale payload differs",
            )
            scalar = dict(
                current_range_values=36 * r * c,
                observer_scalar_additions=extra * 10 * r * c,
                observer_scalar_absolute_values=(36 + 10 * extra) * r * c,
                observer_scalar_maximum_comparisons=26 * r * (c - groups)
                + (10 + 10 * extra) * r * c,
                integer_code_sum_additions=10 * r * c,
                source_code_values=46 * r * c,
                source_scale_values=26 * r * groups,
                scalar_divisions=36 * r * c,
                scalar_roundings=36 * r * c,
                scalar_scale_multiplies=104 * r * n * groups,
                integer_recombine_scalar_additions=30 * r * n * groups,
                scalar_complex_accumulations=36 * r * n * groups,
                conjugate_scalar_assignments=20 * r * n * groups,
                conjugate_scalar_negations=10 * r * n * groups,
                policy_matrix_products=0,
                padded_argument_bytes=256 * count["array_vectors"],
                fixed_fp32_return_bytes=512 * count["array_vectors"],
                padded_product_slots=256 * 128 * count["array_vectors"],
            )
            if chosen[label].get("complex_product_layout"):
                scalar.update(
                    source_packing_scalar_assignments=2 * r * selected_channels,
                    integer_recombine_scalar_additions=(
                        30 * groups - 3 * selected_count
                    )
                    * r
                    * n,
                )
            if chosen[label].get("complex_product_reconstruction"):
                scalar.update(
                    equality_scalar_comparisons=10 * r * c,
                    equality_reduction_operations=10 * r * (c - groups),
                    equality_candidate_rows=count["equality_candidate_rows"],
                    elided_third_vectors=count["elided_third_vectors"],
                    peak_equality_flag_bytes=10 * peak_r * groups,
                    peak_equality_comparison_temporary_bytes=peak_r * min(256, c),
                    integer_recombine_scalar_additions=(
                        30 * r * n * groups
                        - count["recombination_saved_scalar_additions"]
                    ),
                )
            if packed:
                scalar.update(
                    scalar_scale_multiplies=72 * r * n * groups,
                    scalar_complex_accumulations=0,
                    conjugate_scalar_assignments=0,
                    conjugate_scalar_negations=0,
                    coordinate_state_read_bytes=36 * width * r * n * (groups + 1),
                    coordinate_state_write_bytes=36 * width * r * n * groups,
                    coordinate_state_initialization_bytes=36 * width * r * n,
                    coordinate_state_to_fp32_values=36
                    * r
                    * n
                    * (groups + 1)
                    * int(fmt != "fp32"),
                    coordinate_fp32_to_state_values=36
                    * r
                    * n
                    * groups
                    * int(fmt != "fp32"),
                    coordinate_state_admission_values=36
                    * r
                    * n
                    * groups
                    * int(fmt != "fp32"),
                    packed_inverse_scalar_additions=140 * r * n,
                    packed_inverse_scalar_assignments=40 * r * n,
                    packed_inverse_scalar_negations=r * n,
                )
            require(
                all(work[k] == v for k, v in scalar.items()),
                "observer, epilogue or fixed interface work differs",
            )
    return dict(
        report_sha256=digest(path),
        headers_sha256=report["headers_sha256"],
        cases={
            label: dict(
                layers=layers,
                totals={
                    key: sum(row[key] for row in layers.values())
                    for key in next(iter(layers.values()))
                },
            )
            for label, layers in totals.items()
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    result = audit(args.report)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            **provenance,
            **result,
            limitations=[
                "Support records check all real issues, not numerical code correctness, which has an independent wide-dot oracle.",
                "Program bytes assume only within-cohort weight reuse; no physical SRAM schedule, optimal context reuse, total energy or chip clocks is established.",
                "Full-complex and optional36-real typed packing have separate declared arrays, conversion work and initialization traffic; physical banks and aliasing are not established.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
