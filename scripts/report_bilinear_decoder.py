#!/usr/bin/env python3
"""Independent complete-array and geometry audit for bilinear decoder controls.

Reuses NumPy metric/BF16 conversion auditors, never candidate convolution code.
It does not replay matrix products or infer hardware traffic from call counts.
"""

import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np

from activation_pilot import ROOT, digest
from report_headroom_temporal import verify_source
from report_shared_source import image_conversion
from report_winograd import audit_fields, scalar_metrics, write_table
from report_winograd_families import verify_flat_identity


CASES = ("original", "mixed-linear-f2", "mixed-linear-sfc4")


def expected_cases(report):
    include = report["settings"].get("include_hermitian46", False)
    if type(include) is not bool:
        raise ValueError("boolean Hermitian-control declaration required")
    return list(CASES + (("mixed-linear-sfc4-46",) if include else ()))


def load_dense_reference(report, campaign):
    """Bind a zero-row replay to its actual complete dense control campaign."""
    if campaign is None:
        raise ValueError("zero-row audit requires preserved dense controls")
    path = campaign / "report.json"
    reference = json.loads(path.read_text())
    if digest(path) != report.get("dense_control_report_sha256"):
        raise ValueError("dense control report changed")
    if (
        reference["status"] != "complete"
        or reference["kind"] != report["kind"]
        or reference["settings"].get("zero_aware", False)
        or [case["case"] for case in reference["cases"]] != expected_cases(reference)
        or reference["experiments"]["dirty"]
        or reference["engine"]["dirty"]
    ):
        raise ValueError("complete clean dense controls required")
    for field in (
        "input_sha256",
        "input_manifest_sha256",
        "product_backend",
        "product_library_sha256",
        "checkpoint",
    ):
        if report[field] != reference[field]:
            raise ValueError(f"dense control {field} differs")
    if report["engine"] != reference["engine"]:
        raise ValueError("dense control engine differs")
    settings = {
        key: value for key, value in report["settings"].items() if key != "zero_aware"
    }
    reference_settings = {
        key: value
        for key, value in reference["settings"].items()
        if key != "zero_aware"
    }
    if settings != reference_settings:
        raise ValueError("dense control execution settings differ")
    verify_source(reference, ROOT)
    return reference


EXECUTION_FIELDS = (
    "product_invocations",
    "dense_plane_rows",
    "selected_plane_rows",
    "dense_row_n128_windows",
    "selected_row_n128_windows",
    "dense_weight_planes",
    "selected_weight_planes",
    "nonfinite_rhs_planes",
    "lhs_scalar_values_inspected",
    "rhs_scalar_values_inspected",
    "lhs_scalar_values_gathered",
    "output_scalar_values_scattered",
    "output_scalar_values_zero_initialized",
)


def audit_execution(counters, dense_vectors):
    """Sanity-check reported aggregate counters, without certifying row masks."""
    fields = EXECUTION_FIELDS
    if any(type(counters.get(key)) is not int or counters[key] < 0 for key in fields):
        raise ValueError("nonnegative integer execution counters required")
    if counters["dense_row_n128_windows"] != dense_vectors:
        raise ValueError("execution counter differs from independent dense geometry")
    for selected, dense in (
        ("selected_plane_rows", "dense_plane_rows"),
        ("selected_row_n128_windows", "dense_row_n128_windows"),
        ("selected_weight_planes", "dense_weight_planes"),
        ("nonfinite_rhs_planes", "selected_weight_planes"),
        ("product_invocations", "dense_weight_planes"),
        ("selected_weight_planes", "selected_plane_rows"),
        ("dense_weight_planes", "dense_plane_rows"),
        ("lhs_scalar_values_gathered", "lhs_scalar_values_inspected"),
    ):
        if counters[selected] > counters[dense]:
            raise ValueError("inconsistent selected/scanned execution counters")
    if (
        counters["lhs_scalar_values_inspected"] < counters["dense_plane_rows"]
        or counters["rhs_scalar_values_inspected"] < counters["dense_weight_planes"]
    ):
        raise ValueError("operand scan counters cannot cover reported geometry")
    return counters["selected_row_n128_windows"]


def compare_dense_case(campaign, baseline, case, values):
    def geometry(rows):
        return [
            {key: value for key, value in row.items() if key != "product_execution"}
            for row in rows
        ]

    if case["case"] != baseline["case"] or geometry(case["calls"]) != geometry(
        baseline["calls"]
    ):
        raise ValueError("dense control case or complete layer ledger differs")
    expected = load_arrays(campaign, baseline)
    for key in ("raw", "images"):
        if (
            values[key].shape != expected[key].shape
            or values[key].dtype != expected[key].dtype
            or values[key].tobytes() != expected[key].tobytes()
        ):
            raise ValueError(
                "zero-row output bytes differ from preserved dense control"
            )


def load_arrays(campaign, record):
    relative = Path(record["arrays"]).relative_to(Path("results") / campaign.name)
    if ".." in relative.parts:
        raise ValueError("array path escapes campaign")
    path = campaign / relative
    if digest(path) != record["arrays_sha256"]:
        raise ValueError("preserved output container changed")
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in ("raw", "images")}


def audit_call(call, case, narrow):
    batch, channels, _, _ = call["input_shape"]
    out_batch, outputs, height, width = call["output_shape"]
    if min(*call["input_shape"], *call["output_shape"]) < 1 or out_batch != batch:
        raise ValueError("positive matching NCHW geometry required")
    if narrow:
        tile, planes, block = 4, 36, 128
    else:
        algorithms = {
            "mixed-linear-f2": (2, 16, 256),
            "mixed-linear-sfc4": (4, 49, 256),
            "mixed-linear-sfc4-46": (4, 46, 256),
        }
        if case not in algorithms:
            raise ValueError("known bilinear algorithm required")
        tile, planes, block = algorithms[case]
        if case == "mixed-linear-sfc4-46" and call.get("real_products") != planes:
            raise ValueError("nonseparable real-product count changed")
    rows = batch * ceil(height / tile) * ceil(width / tile)
    groups, windows = ceil(channels / block), ceil(outputs / 128)
    vectors = planes * rows * groups * windows
    field = "floating_partial_vectors" if narrow else "integer_partial_vectors"
    if (
        call["K"] != block
        or call["N"] != 128
        or call["tile"] != tile
        or call[field] != vectors
    ):
        raise ValueError("physical bilinear vector count changed")
    if not narrow:
        expected = {
            "activation_groups": planes * rows * groups,
            "activation_scale_logical_bits": planes * rows * groups * 32,
            "output_dequant_scalar_multiplications": 2
            * planes
            * rows
            * groups
            * outputs,
            "activation_bits": 8,
            "weight_bits": 8,
            "activation_scale_bits_per_group": 32,
            "weight_scale_bits_per_group": 32,
        }
        if any(call[key] != value for key, value in expected.items()):
            raise ValueError(
                "linear scale, partial dequantization or operand count changed"
            )
    return vectors


def generate(campaign, inputs, output, dense_controls=None):
    path = campaign / "report.json"
    report = json.loads(path.read_text())
    if (
        report["status"] != "complete"
        or report["kind"] != "sana-bilinear-decoder-controls"
        or [case["case"] for case in report["cases"]] != expected_cases(report)
        or report["experiments"]["dirty"]
        or report["engine"]["dirty"]
    ):
        raise ValueError("complete clean-source matched decoder controls required")
    verify_source(report, ROOT)
    zero_aware = report["settings"].get("zero_aware", False)
    reference = load_dense_reference(report, dense_controls) if zero_aware else None
    if dense_controls is not None and not zero_aware:
        raise ValueError("dense reference supplied for a non-zero-row campaign")
    if (
        digest(inputs / "inputs.npz") != report["input_sha256"]
        or digest(inputs / "inputs.json") != report["input_manifest_sha256"]
    ):
        raise ValueError("frozen input/capture evidence changed")
    count = report["settings"]["count"]
    with np.load(inputs / "inputs.npz", allow_pickle=False) as capture:
        native = capture["raw"][:count].copy()
    original = load_arrays(campaign, report["cases"][0])
    if original["raw"].tobytes() != native.tobytes():
        raise ValueError("original output differs from native capture")
    per_input, cases, calls = [], [], []
    expected_order = None
    for case_index, case in enumerate(report["cases"]):
        label = case["case"]
        if label == "mixed-linear-sfc4-46":
            if verify_flat_identity(case["flat_filter"]) != 5184:
                raise ValueError("complete flat-filter coefficient identity required")
        if case["status"] != "complete" or [
            row["index"] for row in case["per_input"]
        ] != list(range(count)):
            raise ValueError("complete contiguous input outputs required")
        values = load_arrays(campaign, case)
        if reference is not None:
            compare_dense_case(
                dense_controls, reference["cases"][case_index], case, values
            )
        if not np.array_equal(image_conversion(values["raw"]), values["images"]):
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
            per_input.append(
                {"case": label, "index": index, **row["image_vs_original"]}
            )
        vectors = 0
        if label == "original":
            if case["calls"]:
                raise ValueError("native case unexpectedly reports substituted calls")
        else:
            narrow = set(case["narrow_layers"])
            by_input = [
                [row for row in case["calls"] if row["input_index"] == index]
                for index in range(count)
            ]
            order = [row["layer"] for row in by_input[0]]
            if len(case["calls"]) != count * len(order):
                raise ValueError("call records outside the complete input scope")
            if (
                len(set(order)) != len(order)
                or not order
                or any([row["layer"] for row in rows] != order for rows in by_input)
            ):
                raise ValueError("complete repeatable unique layer coverage required")
            if expected_order is not None and order != expected_order:
                raise ValueError("modified cases have different layer scope")
            expected_order = order
            for row in case["calls"]:
                is_narrow = row["layer"] in narrow
                channels = row["input_shape"][1]
                if is_narrow != (
                    36 * ceil(channels / 128) <= 64 * ceil(channels / 256)
                ):
                    raise ValueError("strong narrow-channel control changed")
                current = audit_call(row, label, is_narrow)
                vectors += current
                calls.append(
                    {
                        "case": label,
                        "layer": row["layer"],
                        "input_index": row["input_index"],
                        "dense_input_vectors": current,
                    }
                )
                if "product_execution" in row:
                    calls[-1]["reported_selected_input_vectors"] = audit_execution(
                        row["product_execution"], current
                    )
        current_case = {
            "case": label,
            "dense_input_vectors": vectors,
            **case["image_vs_original"],
        }
        if zero_aware and label != "original":
            current_case["reported_selected_input_vectors"] = audit_execution(
                case["product_execution"], vectors
            )
            if any("product_execution" in row for row in case["calls"]):
                audit_layer_totals(case)
        cases.append(current_case)
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "cases.csv", cases)
    write_table(output / "inputs.csv", per_input)
    write_table(output / "calls.csv", calls)
    summary = {
        "schema": 1,
        "status": "pass",
        "campaign_report_sha256": digest(path),
        "source_commit": report["experiments"]["commit"],
        "auditor_sha256": {
            name: digest(ROOT / "scripts" / name)
            for name in (
                Path(__file__).name,
                "report_shared_source.py",
                "report_winograd.py",
                "report_winograd_families.py",
                "campaign_source_audit.py",
            )
        },
        "original_outputs_byte_identical": True,
        "aggregate_containers_checked": len(cases),
        "per_input_containers_checked": len(per_input),
        "call_records_checked": len(calls),
        "dense_control_outputs_independently_byte_checked": zero_aware,
        "reported_execution_counters_sanity_checked": zero_aware,
        "cases": cases,
        "limitations": [
            "Independent complete-array metrics, BF16 image reconstruction, native bytes, per-input concatenation and dense work geometry; no candidate product replay",
            "Selected-row counts are reported aggregate counters with consistency checks; row masks, operand zero legality and skipped products are not independently replayed",
            "Prepared coefficients, observer cost, SRAM transactions and scheduling need separate evidence",
            "Pixel fidelity on reused inputs is not generative task quality, energy or chip timing",
        ],
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


def audit_layer_totals(case):
    if not case["calls"] or not all(
        "product_execution" in row for row in case["calls"]
    ):
        raise ValueError("complete per-layer execution coverage required")
    for key in EXECUTION_FIELDS:
        if (
            sum(row["product_execution"][key] for row in case["calls"])
            != case["product_execution"][key]
        ):
            raise ValueError("per-layer execution counters differ from case aggregate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dense-controls", type=Path)
    args = parser.parse_args()
    summary = generate(args.campaign, args.inputs, args.output, args.dense_controls)
    print(summary["status"], summary["call_records_checked"], "call records checked")


if __name__ == "__main__":
    main()
