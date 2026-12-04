"""Screen F2 axis subsets and charged output schedules on pinned decoder shapes.

No weights or inference are loaded. The row-primary choice is a diagnostic
ordering, not an energy optimizer or an end-to-end numerically valid policy.
"""

import argparse
import gzip
import json
from math import prod
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from winograd_axis_cost import f2_axis_alternatives, nondominated


ROOT = Path(__file__).resolve().parents[1]


def row_primary_key(row):
    return (
        row["core_partial_vectors"],
        row["external_partial_then_inverse_vector_additions"],
        row["input_transform_scalar_additions_once_per_tile"],
        row["logical_transformed_weight_values"],
        row["axes"],
    )


def analyze_profile(profile):
    operators = []
    for index, call in enumerate(profile["geometry"]["convolution_calls"]):
        rows = []
        for reduction in (128, 256):
            alternatives = f2_axis_alternatives(call, reduction)
            if len(alternatives) < 2:
                continue
            expected = (
                prod(call["output_shape"]) * call["channels"] * prod(call["kernel"])
            )
            if expected != call["macs"]:
                raise ValueError(
                    "retained shape and independently derived MAC count disagree"
                )
            frontier = nondominated(alternatives)
            spatial = [
                axis
                for axis, k in enumerate(call["kernel"])
                if axis >= call["dimensions"] - 2 and k == 3
            ]
            all_axes = [axis for axis, k in enumerate(call["kernel"]) if k == 3]
            traditional = [
                row for row in alternatives if row["axes"] in ([], spatial, all_axes)
            ]
            rows.append(
                {
                    "reduction": reduction,
                    "alternatives": alternatives,
                    "componentwise_frontier_axes": [row["axes"] for row in frontier],
                    "row_primary_all_axis_choice": min(
                        alternatives, key=row_primary_key
                    ),
                    "row_primary_direct_spatial_full_choice": min(
                        traditional, key=row_primary_key
                    ),
                }
            )
        if rows:
            operators.append(
                {
                    "call_index": index,
                    "layer": call["name"],
                    "input_shape": call["input_shape"],
                    "output_shape": call["output_shape"],
                    "kernel": call["kernel"],
                    "macs": call["macs"],
                    "cases": rows,
                }
            )
    total = sum(row["macs"] for row in operators)
    summaries = []
    for reduction in (128, 256):
        summary = {
            "reduction": reduction,
            "candidate_macs": total,
            "extra_axis_choice_strict_vector_improvement_macs": 0,
            "all_axis_selected_dimension_macs": {str(d): 0 for d in range(4)},
            "all_axis_core_partial_vectors": 0,
            "direct_spatial_full_core_partial_vectors": 0,
            "all_axis_external_vector_additions": 0,
            "direct_spatial_full_external_vector_additions": 0,
            "all_axis_input_transform_scalar_additions": 0,
            "direct_spatial_full_input_transform_scalar_additions": 0,
        }
        for operator in operators:
            case = next(
                row for row in operator["cases"] if row["reduction"] == reduction
            )
            chosen = case["row_primary_all_axis_choice"]
            baseline = case["row_primary_direct_spatial_full_choice"]
            if chosen["core_partial_vectors"] < baseline["core_partial_vectors"]:
                summary["extra_axis_choice_strict_vector_improvement_macs"] += operator[
                    "macs"
                ]
            summary["all_axis_selected_dimension_macs"][
                str(chosen["transformed_dimensions"])
            ] += operator["macs"]
            for name, row in (("all_axis", chosen), ("direct_spatial_full", baseline)):
                summary[name + "_core_partial_vectors"] += row["core_partial_vectors"]
                summary[name + "_external_vector_additions"] += row[
                    "external_partial_then_inverse_vector_additions"
                ]
                summary[name + "_input_transform_scalar_additions"] += row[
                    "input_transform_scalar_additions_once_per_tile"
                ]
        summary["extra_axis_choice_strict_vector_improvement_mac_fraction"] = (
            summary["extra_axis_choice_strict_vector_improvement_macs"] / total
            if total
            else 0
        )
        summaries.append(summary)
    return {
        "model": profile["model"],
        "scope": profile["scope"],
        "candidate_macs": total,
        "operators": operators,
        "summary": summaries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profiles",
        type=Path,
        default=ROOT / "reports/statistics/2026-11-30-decoder-geometry",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "winograd_axis_cost.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    models = []
    for path in sorted(args.profiles.glob("*-clean.json.gz")):
        profile = json.loads(gzip.decompress(path.read_bytes()))
        model = analyze_profile(profile)
        model.update(source_profile=path.name, source_sha256=digest(path))
        models.append(model)
    if not models:
        raise ValueError("no pinned profiles found")
    report = {
        "status": "complete",
        "kind": "f2-axis-output-schedule-shape-screen",
        **provenance,
        "scope": __doc__,
        "models": models,
        "assumptions": {
            "output_columns": 128,
            "reduction_widths": [128, 256],
            "tail_policy": "fixed masked transform tiles per executed call; no cross-chunk pairing",
            "input_transform_reuse": "once per source tile across output panels; repeated-panel count also retained",
            "output_schedules": "external K partials then inverse; internal K accumulation; inverse each K then spatial sum",
            "frontier": "componentwise counts, not a weighted energy estimate",
            "selection": "row count first, then external adds, input adds and weight values; diagnostic only",
            "excluded": "source gathering, setup, quantization, physical banks, state traffic, queues, internal accumulation cost, full-network quality",
        },
    }
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(args.output / "report.json", report)
    print(
        "Analyzed all F2 axis subsets for",
        len(models),
        "pinned shape profiles",
        flush=True,
    )


if __name__ == "__main__":
    main()
