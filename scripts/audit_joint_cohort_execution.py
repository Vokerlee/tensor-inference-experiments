"""Verify actual planned cohorts against current and historical controls.

No numerical receiver, planner or model is imported. Source/header accounting
and independent event replay are reused; canonical row hashes are offline proof.
"""

import argparse
import json
from pathlib import Path

from array_evidence_audit import digest
from audit_ordered_column_replay import header_fingerprints
from audit_typed_convolution_storage import event_replay
from convolution_context_headers import read_campaign
from experiment_evidence import save_report, source_provenance
from statistical_jsonl import lines

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "coherent46-rowwise-fp16"
COHORT_FIELDS = {
    "weight_contexts",
    "programmed_weight_payload_bytes",
    "software_integer_matmul_calls",
    "retained_plane_bytes",
    "peak_complex_coordinate_bytes",
    "peak_complex_spatial_bytes",
    "peak_inverse_intermediate_bytes",
    "peak_transformed_source_bytes",
    "peak_encoded_source_bytes",
    "peak_oracle_raw_dot_bytes",
    "peak_coordinate_accumulator_bytes",
    "peak_coordinate_owned_bytes",
    "peak_inverse_column_bytes",
    "peak_inverse_vertical_bytes",
    "peak_internal_result_workspace_bytes",
}


def load(path):
    with lines(path) as stream:
        value = json.load(stream)
    if value["status"] != "complete":
        raise ValueError("complete campaign required")
    return value


def compare_calls(expected, observed):
    if len(expected) != len(observed):
        raise ValueError("complete layer sequence required")
    for before, after in zip(expected, observed, strict=True):
        for key in (
            "layer",
            "input_shape",
            "output_shape",
            "input_identity",
            "output_identity",
        ):
            if before[key] != after[key]:
                raise ValueError("current layer trajectory changed")
        a = {
            key: value
            for key, value in before["work"].items()
            if key not in COHORT_FIELDS
        }
        b = {
            key: value
            for key, value in after["work"].items()
            if key not in COHORT_FIELDS
        }
        if a != b:
            raise ValueError("non-cohort arithmetic, rows or fixed returns changed")


def audit(current_path, control_path, historical_path):
    current, controls, historical = map(
        load, (current_path, control_path, historical_path)
    )
    baseline = next(case for case in current["cases"] if case["case"] == REFERENCE)
    old = next(case for case in historical["cases"] if case["case"] == REFERENCE)
    for report in (controls, historical):
        for key in (
            "reference_sha256",
            "scope_sha256",
            "input_identity",
            "selected_layers",
            "native_repeats",
            "axis",
        ):
            if report[key] != current[key]:
                raise ValueError("matched current input/scope/reference required")
    for key in ("output_identity", "vs_native", "tails"):
        if baseline[key] != old[key]:
            raise ValueError("fresh functional reference changed historical output")
    compare_calls(old["calls"], baseline["calls"])
    old_header = header_fingerprints(historical_path, "case")[REFERENCE]
    fresh_header = header_fingerprints(current_path, "case")[REFERENCE]
    if old_header != fresh_header:
        raise ValueError("diagnostic instrumentation changed historical source headers")
    methods = {}
    for path, report in ((current_path, current), (control_path, controls)):
        labels = [case["case"] for case in report["cases"]]
        _, normalized = read_campaign(path, labels)
        if methods.keys() & normalized.keys():
            raise ValueError("duplicate comparison cases")
        methods.update(normalized)
    settings = None
    result = []
    for label, item in methods.items():
        case = item["case"]
        for key in ("output_identity", "vs_native", "tails", "canonical_source_rows"):
            if case[key] != baseline[key]:
                raise ValueError(
                    "planned output or canonical source codes/scales changed"
                )
        compare_calls(baseline["calls"], case["calls"])
        if "cohort_contract" in case:
            shared = {
                key: value
                for key, value in case["cohort_contract"].items()
                if key != "inverse_layout"
            }
            if settings is not None and settings != shared:
                raise ValueError("matched queue/register/memory capabilities required")
            settings = shared
        layers = []
        for layer, call in item["calls"].items():
            r = call.get("cohort_plan", {}).get(
                "regions_per_batch", current["settings"]["regions_per_batch"]
            )
            events = event_replay(
                item["contexts"][layer],
                r,
                1,
                "lru",
                ordered_columns=case["coordinate_inverse_layout"].startswith(
                    "ordered-column"
                ),
            )
            if events["array_vectors"] != call["work"]["issued_vectors"]:
                raise ValueError("current dispatch rows differ")
            total = call["input_shape"][-1] * call["input_shape"][-2] // 16
            layers.append(
                dict(
                    layer=layer,
                    regions_per_batch=r,
                    total_regions=total,
                    executed_cohorts=(total + r - 1) // r,
                    native_context_requests=call["work"]["weight_contexts"],
                    native_useful_request_payload_bytes=call["work"][
                        "programmed_weight_payload_bytes"
                    ],
                    projected_weight_events=events,
                )
            )
        summary = {
            key: sum(row["projected_weight_events"][key] for row in layers)
            for key in layers[0]["projected_weight_events"]
        }
        result.append(
            dict(
                case=label,
                layers=layers,
                events=summary,
                executed_cohorts=sum(row["executed_cohorts"] for row in layers),
                native_context_requests=sum(
                    row["native_context_requests"] for row in layers
                ),
                native_useful_request_payload_bytes=sum(
                    row["native_useful_request_payload_bytes"] for row in layers
                ),
                final_words_layer_paths_and_canonical_codes_exact=True,
            )
        )
    return dict(
        cases=result,
        historical_reference_headers_exact=fresh_header,
        matched_joint_settings=settings,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("current", "controls", "historical", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "audit_joint_column_storage.py",
            "audit_coherent46_headers.py",
            "audit_ordered_column_replay.py",
            "audit_typed_convolution_storage.py",
            "convolution_context_headers.py",
            "convolution_residency.py",
            "operand_replacement.py",
            "statistical_jsonl.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    result = audit(args.current, args.controls, args.historical)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            **provenance,
            **result,
            inputs=[
                dict(path=str(path.resolve().relative_to(ROOT)), sha256=digest(path))
                for path in (args.current, args.controls, args.historical)
            ],
            limitations=[
                "One existing128px decoder crop/24 layers, not population quality or energy.",
                "CPU context requests are observed; hardware PE programming/ARG fetches are independently projected from their exact dispatch/support. No chip timing or bank proof.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
