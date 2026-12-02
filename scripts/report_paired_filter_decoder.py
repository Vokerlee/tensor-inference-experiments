#!/usr/bin/env python3
"""Independent complete-array, decision and cost audit for routed decoders.

Uses NumPy and standard-library helpers only. The saved observer estimates
are checked as policy inputs, not independently regenerated from activations.
"""

import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np

from array_evidence_audit import (
    audit_fields,
    digest,
    image_conversion,
    load_arrays,
    scalar_metrics,
    write_table,
)
from campaign_source_audit import verify_source
from paired_decoder_audit import INTEGER_FORMATS, audit_call, audit_narrow
from paired_observer_policy_audit import match_fields
from reference_policy_audit import audit_reference_call, audit_reference_case
from product_execution_audit import audit_execution, audit_layer_totals
from shared_bank_audit import audit_bank, audit_shared_call
from streamed_receiver_audit import audit_streamed_call, compare_policy


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("original", None, None),
    ("fixed-f2", "f2", None),
    ("fixed-sfc46", "sfc46", None),
    ("auto-r1-dyadic3", "auto", "dyadic3"),
    ("auto-r1-pot", "auto", "pot"),
)


def decisions(campaign, case, row, index):
    name = f"{case}/decisions/call-{index:06d}.npz"
    if row["decisions"] != name:
        raise ValueError("unexpected decision path")
    path = campaign / name
    if digest(path) != row["decisions_sha256"]:
        raise ValueError("decision container changed")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def audit_preparation(case, shapes, mode, format):
    unique = {
        (row["layer"], row["family"]): row for row in case["routed_weight_preparation"]
    }
    families = ("f2", "sfc46") if mode == "auto" else (mode,)
    expected_keys = {
        (name, family) for name in case["wide_layers"] for family in families
    }
    if set(unique) != expected_keys or len(unique) != len(
        case["routed_weight_preparation"]
    ):
        raise ValueError("complete unique weight preparation required")
    for (name, family), row in unique.items():
        channels, outputs = shapes[name][0][1], shapes[name][1][1]
        planes = 16 if family == "f2" else 46
        stored = planes * 5 * channels * (1 if format == "pot" else 2) + planes * 10
        integer = mode == "auto" and format in INTEGER_FORMATS
        if format == "fp32":
            stored = planes * channels * 5 * 4
        if integer:
            stored = (
                planes
                * ceil(channels / 256)
                * (256 * 5 * INTEGER_FORMATS[format][0] + 5)
            )
        match_fields(
            row,
            {
                "channels": channels,
                "outputs": outputs,
                "weight_code_bytes": planes * ceil(channels / 256) * 256 * outputs,
                "weight_scale_bytes": planes * ceil(channels / 256) * outputs * 4,
                "stored_factor_bytes": stored if mode == "auto" else 0,
                "decoded_factor_bytes": (
                    (stored if integer else planes * channels * 5 * 4)
                    if mode == "auto"
                    else 0
                ),
            },
            "prepared payload or factor extent differs",
        )
        hashes = [row["weight_codes_sha256"], row["weight_scales_sha256"]]
        if mode == "auto":
            keys = (
                {
                    "projection_codes",
                    "residual_codes",
                    "projection_header",
                    "residual_header",
                    "residual_shift",
                }
                if integer
                else {"delta_factor", "source_factor", "residual_factor"}
            )
            if set(row["decoded_factor_sha256"]) != keys:
                raise ValueError("complete decoded-factor hash provenance required")
            if integer:
                coefficient_bytes, component_bits = INTEGER_FORMATS[format]
                match_fields(
                    row["observer_arithmetic"],
                    {
                        "coefficient_bits": (
                            12 if format in ("int12-r12", "ipot12-r12") else 8
                        ),
                        "component_bits": component_bits,
                        "execution_container": "torch.int64",
                        "postscale_dtype": "torch.float32",
                        "fractional_bits": 7,
                    },
                    "integer observer arithmetic differs",
                )
                if format.startswith("ipot"):
                    match_fields(
                        row["observer_arithmetic"],
                        {"coefficient_encoding": "signed_pot_tags"},
                        "integer coefficient encoding differs",
                    )
            hashes.extend(row["decoded_factor_sha256"].values())
        if any(
            not isinstance(value, str)
            or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
            for value in hashes
        ):
            raise ValueError("invalid prepared-array hash provenance")


def generate(campaign, inputs, fixed_controls, output):
    path = campaign / "report.json"
    report = json.loads(path.read_text())
    source_commit = verify_source(report, ROOT)
    if report["kind"] != "sana-paired-observer-decoder" or report["engine"]["dirty"]:
        raise ValueError("complete clean routed decoder required")
    settings = report["settings"]
    count = settings["count"]
    if (
        type(count) is not int
        or count < 1
        or type(settings["tile_batch"]) is not int
        or settings["tile_batch"] < 1
    ):
        raise ValueError("positive input and tile counts required")
    match_fields(
        settings,
        {
            "narrow_tile_batch": 64,
            "minimum_outputs": 128,
            "rank": 1,
            "margin": 1,
            "zero_aware": True,
            "TF32": False,
        },
        "routed execution settings differ",
    )
    formats = settings["formats"]
    if (
        not isinstance(formats, list)
        or not formats
        or len(set(formats)) != len(formats)
        or any(
            format not in ("fp32", "pot", "dyadic3", *INTEGER_FORMATS)
            for format in formats
        )
    ):
        raise ValueError("unique known observer formats required")
    cases = (*CASES[:3], *(("auto-r1-" + format, "auto", format) for format in formats))
    if settings.get("shared_weight_control", False):
        cases += tuple(
            ("auto-r1-" + format + "-shared-bank", "auto", format) for format in formats
        )
    if settings.get("stream_shared_inverse_control", False):
        if not settings.get("shared_weight_control", False):
            raise ValueError("streamed controls require the shared-bank control")
        cases += tuple(
            ("auto-r1-" + format + "-shared-bank-streamed-inverse", "auto", format)
            for format in formats
        )
    if settings.get("frozen_reference_control", False):
        if not settings.get("stream_shared_inverse_control", False):
            raise ValueError("frozen reference requires matched live streamed control")
        cases += tuple(
            (
                "auto-r1-" + format + "-shared-bank-streamed-inverse-frozen-reference",
                "auto",
                format,
            )
            for format in formats
        )
    if [row["case"] for row in report["cases"]] != [row[0] for row in cases]:
        raise ValueError("complete unique routed cases required")
    if (
        digest(inputs / "inputs.npz") != report["input_sha256"]
        or digest(inputs / "inputs.json") != report["input_manifest_sha256"]
    ):
        raise ValueError("native input provenance differs")
    old_path = fixed_controls / "report.json"
    if digest(old_path) != report["fixed_control_report_sha256"]:
        raise ValueError("old fixed controls changed")
    old = json.loads(old_path.read_text())
    verify_source(old, ROOT)
    if old["settings"]["count"] < count:
        raise ValueError("old controls contain too few inputs")
    for field in (
        "checkpoint",
        "engine",
        "product_library_sha256",
        "input_sha256",
        "input_manifest_sha256",
    ):
        if old[field] != report[field]:
            raise ValueError("old fixed execution provenance differs")
    old_cases = {row["case"]: row for row in old["cases"]}
    geometry = {
        (row["input_index"], row["layer"]): (row["input_shape"], row["output_shape"])
        for row in old_cases["mixed-linear-f2"]["calls"]
        if row["input_index"] < count
    }
    order = [
        row["layer"]
        for row in old_cases["mixed-linear-f2"]["calls"]
        if row["input_index"] == 0
    ]
    if (
        not order
        or len(order) != len(set(order))
        or len(geometry) != count * len(order)
    ):
        raise ValueError("complete unique reference layer geometry required")
    with np.load(inputs / "inputs.npz", allow_pickle=False) as capture:
        native = capture["raw"][:count].copy()
    original = load_arrays(campaign, report["cases"][0])
    if (
        original["raw"].shape != native.shape
        or original["raw"].dtype != native.dtype
        or original["raw"].tobytes() != native.tobytes()
    ):
        raise ValueError("native decoder output differs from capture")
    case_rows, input_rows, call_rows, comparisons = [], [], [], []
    shared_comparisons, streamed_comparisons, case_arrays = [], [], {}
    cases_by_label = {case["case"]: case for case in report["cases"]}
    decision_count = 0
    for case, (label, mode, format) in zip(report["cases"], cases):
        if case["status"] != "complete" or [
            row["index"] for row in case["per_input"]
        ] != list(range(count)):
            raise ValueError("complete contiguous per-input evidence required")
        values = load_arrays(campaign, case)
        frozen = label.endswith("-shared-bank-streamed-inverse-frozen-reference")
        stream = label.endswith("-shared-bank-streamed-inverse") or frozen
        shared = label.endswith("-shared-bank") or stream
        policy_changes = []
        if shared:
            original_label = (
                label.removesuffix("-frozen-reference").removesuffix(
                    "-streamed-inverse"
                )
                if stream
                else label.removesuffix("-shared-bank")
            )
            baseline_values = case_arrays[original_label]
            if not stream and any(
                values[key].shape != baseline_values[key].shape
                or values[key].dtype != baseline_values[key].dtype
                or values[key].tobytes() != baseline_values[key].tobytes()
                for key in ("raw", "images")
            ):
                raise ValueError(
                    "shared decoder differs from independent receiver bytes"
                )
        case_arrays[label] = values
        converted = image_conversion(values["raw"])
        if values["images"].dtype != converted.dtype or not np.array_equal(
            values["images"], converted
        ):
            raise ValueError("independent BF16 image conversion differs")
        for array, metric in (
            ("raw", "raw_vs_original"),
            ("images", "image_vs_original"),
        ):
            audit_fields(scalar_metrics(values[array], original[array]), case[metric])
        for index, row in enumerate(case["per_input"]):
            single = load_arrays(campaign, row)
            for array, metric in (
                ("raw", "raw_vs_original"),
                ("images", "image_vs_original"),
            ):
                if (
                    single[array].tobytes()
                    != values[array][index : index + 1].tobytes()
                ):
                    raise ValueError("per-input output differs from aggregate")
                audit_fields(
                    scalar_metrics(single[array], original[array][index : index + 1]),
                    row[metric],
                )
            input_rows.append(
                {"case": label, "index": index, **row["image_vs_original"]}
            )
        if label in ("fixed-f2", "fixed-sfc46"):
            previous = load_arrays(
                fixed_controls,
                old_cases[
                    "mixed-linear-f2" if label == "fixed-f2" else "mixed-linear-sfc4-46"
                ],
            )
            comparisons.append(
                {
                    "case": label,
                    "raw_byte_identical": values["raw"].tobytes()
                    == previous["raw"][:count].tobytes(),
                    "image_byte_identical": values["images"].tobytes()
                    == previous["images"][:count].tobytes(),
                    "raw_vs_old_control": scalar_metrics(
                        values["raw"], previous["raw"][:count]
                    ),
                }
            )
        total = 0
        if mode is None:
            if case["calls"]:
                raise ValueError("native case unexpectedly substitutes layers")
        else:
            match_fields(
                case,
                {"mode": mode, "observer_format": format, "margin": 1},
                "case policy differs",
            )
            expected_narrow = {
                name
                for name in order
                if 36 * ceil(geometry[(0, name)][0][1] / 128)
                <= 64 * ceil(geometry[(0, name)][0][1] / 256)
            }
            if (
                set(case["narrow_layers"]) != expected_narrow
                or set(case["wide_layers"]) != set(order) - expected_narrow
            ):
                raise ValueError("strong narrow/wide control differs")
            if len(case["narrow_layers"]) != len(expected_narrow) or len(
                case["wide_layers"]
            ) != len(order) - len(expected_narrow):
                raise ValueError("duplicate layer declaration")
            audit_preparation(
                case, {name: geometry[(0, name)] for name in order}, mode, format
            )
            banks = {}
            if shared:
                banks = {row["layer"]: row for row in case["shared_weight_banks"]}
                if set(banks) != set(case["wide_layers"]) or len(banks) != len(
                    case["shared_weight_banks"]
                ):
                    raise ValueError("one shared bank per wide layer required")
                baseline_case = cases_by_label[original_label]
                for before, after in zip(
                    baseline_case["routed_weight_preparation"],
                    case["routed_weight_preparation"],
                ):
                    for key in (
                        "layer",
                        "family",
                        "weight_codes_sha256",
                        "weight_scales_sha256",
                        "decoded_factor_sha256",
                    ):
                        if before[key] != after[key]:
                            raise ValueError(
                                "shared preparation changed original logical coefficients or factors"
                            )
                for name, bank in banks.items():
                    audit_bank(
                        bank,
                        [
                            row
                            for row in case["routed_weight_preparation"]
                            if row["layer"] == name
                        ],
                    )
            if [(row["input_index"], row["layer"]) for row in case["calls"]] != [
                (i, name) for i in range(count) for name in order
            ]:
                raise ValueError("complete ordered layer coverage required")
            for number, row in enumerate(case["calls"]):
                shapes = geometry[(row["input_index"], row["layer"])]
                if (row["input_shape"], row["output_shape"]) != shapes:
                    raise ValueError("layer shape differs from fixed graph")
                if row["layer"] in expected_narrow:
                    dense = audit_narrow(row)
                else:
                    arrays = decisions(campaign, label, row, number)
                    if shared:
                        previous_call = baseline_case["calls"][number]
                        previous_arrays = decisions(
                            campaign, original_label, previous_call, number
                        )
                        reference_mask = (
                            audit_reference_call(
                                row, arrays, previous_call, previous_arrays, number
                            )
                            if frozen
                            else None
                        )
                        checker = audit_streamed_call if stream else audit_shared_call
                        dense = checker(
                            row,
                            arrays,
                            banks[row["layer"]],
                            format=format,
                            margin=1,
                            tile_batch=settings["tile_batch"],
                            reference_mask=reference_mask,
                        )
                        if stream and not frozen:
                            policy_changes.append(
                                compare_policy(
                                    previous_call, row, previous_arrays, arrays, number
                                )
                            )
                        if not stream and any(
                            arrays[key].dtype != previous_arrays[key].dtype
                            or arrays[key].shape != previous_arrays[key].shape
                            or arrays[key].tobytes() != previous_arrays[key].tobytes()
                            for key in (
                                "selected_sfc46",
                                "estimated_f2",
                                "estimated_sfc46",
                            )
                        ):
                            raise ValueError("shared saved live policy values differ")
                        if not stream and (
                            row["product_execution"]["selected_row_n128_windows"]
                            != previous_call["product_execution"][
                                "selected_row_n128_windows"
                            ]
                        ):
                            raise ValueError(
                                "shared receiver changed selected row windows"
                            )
                    else:
                        dense = audit_call(
                            row,
                            arrays,
                            mode=mode,
                            format=format,
                            margin=1,
                            tile_batch=settings["tile_batch"],
                        )
                    decision_count += 1
                issued = audit_execution(row["product_execution"], dense)
                total += dense
                call_rows.append(
                    {
                        "case": label,
                        "layer": row["layer"],
                        "input_index": row["input_index"],
                        "dense_selected_algorithm_vectors": dense,
                        "reported_issued_vectors": issued,
                        "regions": row.get("regions", 0),
                        "selected_sfc46_regions": row.get("selected_sfc46_regions", 0),
                        "observer_multiplications": row.get("observer", {}).get(
                            "scalar_multiplications", 0
                        ),
                        "observer_additions": row.get("observer", {}).get(
                            "scalar_additions", 0
                        ),
                        **{
                            "observer_" + key: row.get("observer", {}).get(key, 0)
                            for key in (
                                "integer_coefficient_multiplications",
                                "integer_coefficient_shift_selections",
                                "integer_coefficient_sign_controls",
                                "integer_coefficient_zero_controls",
                                "integer_component_squares",
                                "integer_additions_before_reductions",
                                "integer_reduction_additions",
                                "integer_component_rounded_right_shifts",
                                "floating_group_scale_multiplications",
                                "floating_state_squares",
                                "source_fractional_residual_roundings",
                            )
                        },
                        "maximum_fp32_source_bytes": row.get(
                            "maximum_fp32_source_bytes", 0
                        ),
                        "maximum_encoded_source_bytes": row.get(
                            "maximum_encoded_source_bytes", 0
                        ),
                        "maximum_fractional_residual_bytes": row.get(
                            "maximum_fractional_residual_bytes", 0
                        ),
                        **{
                            key: row.get("shared_receiver", {}).get(key, 0)
                            for key in (
                                "streamed_inverse_scalar_additions",
                                "streamed_inverse_scalar_multiplications",
                                "streamed_inverse_coefficient_uses",
                                "proposed_int8_result_panel_bound_bytes",
                                "maximum_reference_argument_temporaries_bytes",
                            )
                        },
                    }
                )
            audit_layer_totals(case)
            issued = audit_execution(case["product_execution"], total)
        case_rows.append(
            {
                "case": label,
                "dense_selected_algorithm_vectors": total,
                "reported_issued_vectors": issued if mode is not None else 0,
                **case["image_vs_original"],
            }
        )
        if shared and not stream:
            shared_comparisons.append(
                {
                    "case": label,
                    "baseline": original_label,
                    "raw_byte_identical": True,
                    "image_byte_identical": True,
                    "policy_calls_byte_identical": count * len(banks),
                }
            )
        if frozen:
            audit_reference_case(case, baseline_case)
        if stream and not frozen:
            streamed_comparisons.append(
                {
                    "case": label,
                    "baseline": original_label,
                    **{
                        key + "_byte_identical": values[key].shape
                        == baseline_values[key].shape
                        and values[key].dtype == baseline_values[key].dtype
                        and values[key].tobytes() == baseline_values[key].tobytes()
                        for key in ("raw", "images")
                    },
                    "raw_vs_materialized": scalar_metrics(
                        values["raw"], baseline_values["raw"]
                    ),
                    "image_vs_materialized": scalar_metrics(
                        values["images"], baseline_values["images"]
                    ),
                    "policy_calls": policy_changes,
                }
            )
    if report.get("shared_bank_comparisons", []) != shared_comparisons:
        raise ValueError(
            "recorded shared-bank comparisons differ from independent audit"
        )
    if len(report["fixed_control_comparisons"]) != len(comparisons):
        raise ValueError("missing fixed-control comparison")
    recorded_streams = report.get("streamed_inverse_comparisons", [])
    if len(recorded_streams) != len(streamed_comparisons):
        raise ValueError("missing streamed inverse comparison")
    for recorded, expected in zip(recorded_streams, streamed_comparisons):
        match_fields(
            recorded,
            {
                key: value
                for key, value in expected.items()
                if key not in ("raw_vs_materialized", "image_vs_materialized")
            },
            "streamed byte or downstream-policy comparison differs",
        )
        for key in ("raw_vs_materialized", "image_vs_materialized"):
            audit_fields(expected[key], recorded[key])
    for recorded, expected in zip(report["fixed_control_comparisons"], comparisons):
        match_fields(
            recorded,
            {
                key: expected[key]
                for key in ("case", "raw_byte_identical", "image_byte_identical")
            },
            "old fixed-control bytes differ from recorded comparison",
        )
        audit_fields(expected["raw_vs_old_control"], recorded["raw_vs_old_control"])
    summary = {
        "status": "pass",
        "campaign_report_sha256": digest(path),
        "source_commit": source_commit,
        "aggregate_containers_checked": len(case_rows),
        "per_input_containers_checked": len(input_rows),
        "call_records_checked": len(call_rows),
        "decision_containers_checked": decision_count,
        "original_outputs_byte_identical": True,
        "cases": case_rows,
        "fixed_control_comparisons": comparisons,
        "shared_bank_comparisons": shared_comparisons,
        "streamed_inverse_comparisons": streamed_comparisons,
        "frozen_reference_controls": [
            {
                "case": case["case"],
                "reference_case": case["reference_policy"]["reference_case"],
                "regions_different_from_live_rule": sum(
                    row.get("reference_policy", {}).get(
                        "regions_different_from_live_rule", 0
                    )
                    for row in case["calls"]
                ),
                "comparisons": {
                    comparison: {
                        field: scalar_metrics(
                            case_arrays[case["case"]][field],
                            case_arrays[label][field],
                        )
                        for field in ("raw", "images")
                    }
                    for comparison, label in (
                        (
                            "materialized_reference",
                            case["reference_policy"]["reference_case"],
                        ),
                        (
                            "live_streamed",
                            case["case"].removesuffix("-frozen-reference"),
                        ),
                    )
                },
                "scope": "Offline matched choices; differences are conditional interventions, not additive causal shares or a deployed policy",
            }
            for case in report["cases"]
            if "reference_policy" in case
        ],
        "shared_program_requests": [
            {
                "case": case["case"],
                **{
                    key: sum(
                        row.get("shared_receiver", {}).get(key, 0)
                        for row in case["calls"]
                    )
                    for key in (
                        "conditional_independent_panel_requests",
                        "conditional_fused_panel_requests",
                        "conditional_saved_panel_requests",
                        "conditional_independent_valid_code_bytes",
                        "conditional_fused_valid_code_bytes",
                    )
                },
            }
            for case in report["cases"]
            if "shared_weight_banks" in case
        ],
        "auditor_sha256": {
            name: digest(ROOT / "scripts" / name)
            for name in (
                "report_paired_filter_decoder.py",
                "paired_decoder_audit.py",
                "array_evidence_audit.py",
                "product_execution_audit.py",
                "campaign_source_audit.py",
                "paired_observer_policy_audit.py",
                "paired_observer_audit.py",
                "shared_bank_audit.py",
                "streamed_receiver_audit.py",
                "reference_policy_audit.py",
            )
        },
        "limitations": [
            "Independent complete-array metrics, BF16 image reconstruction, native bytes, per-input concatenation, decisions and count geometry",
            "Full-graph observer estimates, receiving products and prepared factors are not independently replayed from live activations",
            "Zero-row counts have consistency checks, but operand zero legality and skipped products are not independently reconstructed",
            "Materialized tensor extents are not a target-buffer schedule, traffic, cycles or energy; reused-input pixel fidelity is not task quality",
            "Shared-bank maps/hashes, request unions and selected cost fields are independently checked; recorded zero flags are not regenerated from full operands",
            "Stream inverse counts and explicit buffer envelopes are geometry checks; reference staging with contiguous copies is bounded, not allocator-level replay",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (
        ("cases.csv", case_rows),
        ("inputs.csv", input_rows),
        ("calls.csv", call_rows),
    ):
        write_table(output / name, rows)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--fixed-controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            generate(args.campaign, args.inputs, args.fixed_controls, args.output)
        )
    )


if __name__ == "__main__":
    main()
