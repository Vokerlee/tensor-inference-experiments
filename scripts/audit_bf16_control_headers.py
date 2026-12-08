"""Independently audit BF16 control coverage, work and declared state sizes.

No numerical receiver, quantizer, decoder or product provider is imported.
Operand uses and interface events remain distinct from energy or chip clocks.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from statistical_jsonl import lines

ROOT = Path(__file__).resolve().parents[1]
METHOD_GEOMETRY = {
    "classic-f4": (36, 1, 16, 6),
    "quadratic-f4": (49, 1, 16, 6),
    "f2": (16, 4, 4, 4),
    "f4": (36, 1, 16, 6),
    "one-axis": (4, 8, 2, 4),
}


def method(case):
    return case.get("bf16_method", case.get("f4_integer_method"))


def audit(path):
    with lines(path) as stream:
        report = json.load(stream)
    if report["status"] != "complete":
        raise ValueError("complete campaign required")
    headers = path.parent / report["headers"]
    if digest(headers) != report["headers_sha256"]:
        raise ValueError("header container changed")
    cases = {c["case"]: c for c in report["cases"]}
    if len(cases) != len(report["cases"]):
        raise ValueError("unique cases required")
    chosen = {
        k: v for k, v in cases.items() if "bf16_method" in v or "f4_integer_method" in v
    }
    if not chosen:
        raise ValueError("BF16 comparison required")
    expected, seen, totals = set(), set(), {}
    batch = report["settings"]["regions_per_batch"]
    for label, case in chosen.items():
        if case["status"] != "complete" or method(case) not in METHOD_GEOMETRY:
            raise ValueError("complete supported BF16 case required")
        if len({c["layer"] for c in case["calls"]}) != len(case["calls"]):
            raise ValueError("unique layer calls required")
        totals[label] = {}
        for call in case["calls"]:
            h, w = call["input_shape"][-2:]
            expected.update(
                (label, call["layer"], i) for i in range(0, h * w // 16, batch)
            )
    with gzip.open(headers, "rt") as stream:
        for line in stream:
            record = json.loads(line)
            if record["case"] not in chosen:
                continue
            label, layer, start = record["case"], record["layer"], record["batch_start"]
            visit = label, layer, start
            if visit not in expected or visit in seen:
                raise ValueError("unique declared BF16 region required")
            seen.add(visit)
            case = chosen[label]
            call = next(c for c in case["calls"] if c["layer"] == layer)
            h, w = call["input_shape"][-2:]
            locations = [[y, x] for y in range(0, h, 4) for x in range(0, w, 4)]
            if record["locations_yx"] != locations[start : start + batch]:
                raise ValueError("complete matching region geometry required")
            regions = len(record["locations_yx"])
            planes, factor, area, extent = METHOD_GEOMETRY[method(case)]
            windows = factor * regions
            reduction = call["input_shape"][1] * (
                3 if method(case) == "one-axis" else 1
            )
            element_bytes = 1 if "f4_integer_method" in case else 2
            block = 256 if element_bytes == 1 else 128
            if [g["channel_start"] for g in record["groups"]] != list(
                range(0, reduction, block)
            ):
                raise ValueError("complete declared K blocks required")
            layer_total = totals[label].setdefault(
                layer,
                dict(
                    array_vectors=0,
                    valid_macs=0,
                    valid_lhs_bytes=0,
                    weight_payload_bytes=0,
                    weight_contexts=0,
                ),
            )
            for group in record["groups"]:
                k = min(block, reduction - group["channel_start"])
                if group["source_identity"]["shape"] != [planes, windows, k]:
                    raise ValueError("source shape differs from BF16 geometry")
                support = np.asarray(
                    group["code_coordinate_active"]
                    if element_bytes == 1
                    else group["source_coordinate_active"],
                    bool,
                )
                if support.shape != (planes, windows):
                    raise ValueError("complete support rows required")
                if [p["panel_start"] for p in group["panels"]] != list(
                    range(0, call["output_shape"][1], 128)
                ):
                    raise ValueError("complete N128 panels required")
                for panel in group["panels"]:
                    n = min(128, call["output_shape"][1] - panel["panel_start"])
                    weights = np.asarray(panel["weight_coordinate_active"], bool)
                    if weights.shape != (planes,):
                        raise ValueError("one weight support flag per plane required")
                    active = support & weights[:, None]
                    counts = active.sum(axis=1)
                    if counts.tolist() != panel["issued_vectors_by_plane"]:
                        raise ValueError("independent supported issue counts differ")
                    layer_total["array_vectors"] += int(counts.sum())
                    layer_total["valid_macs"] += int(counts.sum()) * k * n
                    layer_total["valid_lhs_bytes"] += (
                        int(counts.sum()) * element_bytes * k
                    )
                    layer_total["weight_contexts"] += int((counts > 0).sum())
                    layer_total["weight_payload_bytes"] += (
                        int((counts > 0).sum()) * element_bytes * k * n
                    )
    if seen != expected:
        raise ValueError("all BF16 regions required, including zero-work regions")
    for label, layers in totals.items():
        for call in chosen[label]["calls"]:
            count, data = layers[call["layer"]], call["work"]
            for key, field in (
                ("array_vectors", "issued_vectors"),
                ("array_vectors", "fixed_return_vectors"),
                ("valid_macs", "valid_macs"),
                ("valid_lhs_bytes", "valid_lhs_bytes"),
                ("weight_contexts", "weight_contexts"),
                ("weight_payload_bytes", "programmed_weight_payload_bytes"),
            ):
                if count[key] != data[field]:
                    raise ValueError(
                        "observed work disagrees with independent BF16 headers"
                    )
            h, w = call["input_shape"][-2:]
            r, n = min(batch, h * w // 16), min(128, call["output_shape"][1])
            p, factor, area, extent = METHOD_GEOMETRY[method(chosen[label])]
            state_format = chosen[label].get("coordinate_state_format", "fp32")
            if state_format not in ("fp32", "fp16", "bf16"):
                raise ValueError("declared coordinate format required")
            item_bytes = 4 if state_format == "fp32" else 2
            expected_sizes = dict(
                peak_coordinate_accumulator_bytes=item_bytes * p * factor * r * n,
                peak_spatial_result_bytes=64 * r * n,
                retained_plane_bytes=(item_bytes * p * factor + 64) * r * n,
            )
            if "coordinate_state_format" in chosen[label]:
                layout = chosen[label]["coordinate_inverse_layout"]
                channels, outputs = call["input_shape"][1], call["output_shape"][1]
                regions, groups = h * w // 16, (channels + 255) // 256
                values = p * regions * outputs
                updates = values * groups
                narrow = int(state_format != "fp32")
                state_work = dict(
                    coordinate_state_read_bytes=(updates + values) * item_bytes,
                    coordinate_state_write_bytes=updates * item_bytes,
                    coordinate_state_to_fp32_values=(updates + values) * narrow,
                    coordinate_fp32_to_state_values=updates * narrow,
                    coordinate_state_admission_values=updates * narrow,
                    coordinate_state_initialization_bytes=values * item_bytes,
                )
                if any(data.get(k) != v for k, v in state_work.items()):
                    raise ValueError("state traffic or conversion work differs")
                rank = int(p**0.5)
                owned = (p * item_bytes + 4 + 4 * int(state_format == "bf16")) * r * n
                expected_sizes["peak_coordinate_storage_working_bytes"] = owned
                if layout == "column":
                    expected_sizes.update(
                        peak_inverse_column_bytes=rank * r * n * 4,
                        peak_inverse_vertical_bytes=4 * rank * r * n * 4,
                        peak_internal_result_workspace_bytes=owned
                        + max(5 * rank, 4 * rank + 16) * r * n * 4,
                    )
                    if data.get("peak_inverse_materialized_widen_bytes", 0):
                        raise ValueError(
                            "column path materialized full wide coordinates"
                        )
                    if (
                        data.get("column_inverse_scalar_additions")
                        != 154 * regions * outputs
                    ):
                        raise ValueError("column inverse arithmetic differs")
                elif layout == "legacy" and narrow:
                    expected_sizes.update(
                        peak_inverse_materialized_widen_bytes=p * r * n * 4,
                        peak_internal_result_workspace_bytes=owned
                        + (p + 4 * rank + 16) * r * n * 4,
                    )
                else:
                    raise ValueError("explicit supported inverse layout required")
            if any(data[field] != value for field, value in expected_sizes.items()):
                raise ValueError("declared coordinate/spatial state differs")
            if (
                data["padded_argument_bytes"] != 256 * count["array_vectors"]
                or data["fixed_fp32_return_bytes"] != 512 * count["array_vectors"]
            ):
                raise ValueError("fixed interface capacity accounting differs")
    return dict(
        report_sha256=digest(path),
        headers_sha256=report["headers_sha256"],
        cases={
            label: dict(
                layers=layers,
                totals={
                    key: sum(layer[key] for layer in layers.values())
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
                "Conditional program bytes reuse weights only within each recorded bounded region cohort; global prepared-weight storage and local programming traffic are different.",
                "Logical operand uses, fixed interface capacity and materialized numerical state do not establish physical SRAM ports, scheduling, target timing or energy.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
