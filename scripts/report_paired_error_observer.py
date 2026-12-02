#!/usr/bin/env python3
"""Independent NumPy audit of saved paired-error observer campaigns.

No candidate observer, codec, preparation or product executor is imported.
Receiving-weight preparation remains declared provenance, not replayed here.
"""

import argparse
import hashlib
import json
from math import ceil
from pathlib import Path

import numpy as np

from campaign_source_audit import verify_source
from paired_observer_audit import (
    audit_factors,
    audit_prediction,
    audit_source_inputs,
    bounded,
    identical,
)
from paired_observer_policy_audit import FORMATS, MARGINS, audit_policies, match_fields
from report_winograd_families import verify_flat_identity


ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("f2", "sfc46")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_arrays(directory, record, expected_name):
    if record["arrays"] != expected_name:
        raise ValueError("unexpected evidence filename")
    path = directory / expected_name
    if digest(path) != record["arrays_sha256"]:
        raise ValueError("array container hash differs")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def error_squared(values, reference):
    if values.shape != reference.shape or not np.isfinite(values).all():
        raise ValueError("candidate output geometry or finiteness differs")
    difference = values.astype(np.float64) - reference
    return np.sum(difference.reshape(len(values), -1) ** 2, axis=-1)


def generate(campaign, source_probe, candidate_probe, output):
    paths = [
        directory / "report.json"
        for directory in (campaign, source_probe, candidate_probe)
    ]
    report, source, candidate = [json.loads(path.read_text()) for path in paths]
    source_commit = verify_source(report, ROOT)
    verify_source(source, ROOT)
    verify_source(candidate, ROOT)
    if (
        report["kind"] != "paired-error-observer-probe"
        or report["source_probe_sha256"] != digest(paths[1])
        or report["candidate_probe_sha256"] != digest(paths[2])
        or candidate["source_probe_sha256"] != digest(paths[1])
        or not source["native_matches_capture"]
        or not candidate["standard_outputs_byte_exact"]
        or report["checkpoint"] != source["checkpoint"]
        or candidate["checkpoint"] != source["checkpoint"]
        or report["label_engine"] != candidate["engine"]
        or candidate["engine"] != source["engine"]
        or report["label_product_library_sha256"] != candidate["product_library_sha256"]
        or candidate["product_library_sha256"] != source["product_library_sha256"]
    ):
        raise ValueError("complete matched source and label provenance required")
    expected_settings = {
        "ranks": [0, 1, 2],
        "coefficient_formats": list(FORMATS),
        "estimated_ratio_limits": list(MARGINS),
        "K": 256,
        "N": 128,
        "activation_format": "linear",
        "weight_format": "linear",
        "activation_bits": 8,
        "weight_bits": 8,
        "execution": "CPU observations only",
    }
    if report["settings"] != expected_settings:
        raise ValueError("observer settings differ")
    operators = report["operators"]
    if (
        not operators
        or len(operators) != len(source["operators"])
        or len(operators) != len(candidate["operators"])
    ):
        raise ValueError("complete matched operator set required")
    unique = {
        (row["operator"], row["family"], row["rank"], row["format"]): row
        for row in report["rows"]
    }
    if len(unique) != len(report["rows"]) or len(unique) != len(operators) * 24:
        raise ValueError("complete unique observer rows required")
    identity_entries = verify_flat_identity(candidate["families"]["sfc4-46"])
    estimates, baselines, candidates, checks = {}, [], [], []
    for number, operator in enumerate(operators):
        native, label = source["operators"][number], candidate["operators"][number]
        channels, outputs = native["patch_shape"][1], native["output_shape"][1]
        regions = native["patch_shape"][0]
        narrow = 36 * ceil(channels / 128) <= 64 * ceil(channels / 256)
        bv = (
            36 * ceil(channels / 128) if narrow else 64 * ceil(channels / 256)
        ) * ceil(outputs / 128)
        cv = 46 * ceil(channels / 256) * ceil(outputs / 128)
        expected = {
            "operator": number,
            "layer": native["layer"],
            "narrow_control": narrow,
            "source_arrays_sha256": native["arrays_sha256"],
            "candidate_arrays_sha256": label["arrays_sha256"],
            "baseline_vectors_per_region": bv,
            "candidate_vectors_per_region": cv,
        }
        if label["layer"] != native["layer"]:
            raise ValueError("operator, labels or independent work geometry differs")
        match_fields(
            operator, expected, "operator, labels or independent work geometry differs"
        )
        captured = read_arrays(source_probe, native, f"operator{number:03d}.npz")
        labels = read_arrays(candidate_probe, label, f"operator{number:03d}.npz")
        if list(captured["patches"].shape) != native["patch_shape"]:
            raise ValueError("native patch geometry differs")
        baseline = captured[("f4-bf16" if narrow else "f2-linear") + "-error_squared"]
        candidate_error = labels["sfc4-46-linear-error_squared"]
        baselines.append(baseline)
        candidates.append(candidate_error)
        families = {row["family"]: row for row in operator["families"]}
        if set(families) != set(FAMILIES) or len(operator["families"]) != 2:
            raise ValueError("two unique observer families required")
        directory = campaign / f"operator{number:03d}"
        reference = captured["reference_fp64"]
        for family in FAMILIES:
            input_record = families[family]
            inputs = read_arrays(directory, input_record, family + "-input.npz")
            nr, subtiles, input_ratio = audit_source_inputs(
                inputs, captured["patches"], family, candidate["families"]["sfc4-46"]
            )
            if (
                nr != regions
                or input_record["regions"] != regions
                or input_record["subtiles"] != subtiles
            ):
                raise ValueError("region grouping differs")
            actual = (
                captured["f2-linear-error_squared"]
                if family == "f2"
                else candidate_error
            )
            identical(inputs["actual_error_squared"], actual, "actual error labels")
            identical(
                inputs["baseline_error_squared"], baseline, "baseline error labels"
            )
            measured = error_squared(
                (
                    captured["f2-linear-output"]
                    if family == "f2"
                    else labels["sfc4-46-linear-output"]
                ),
                reference,
            )
            bounded(
                actual,
                measured,
                measured,
                reference[0].size + 3,
                np.float64,
                "actual SSE",
            )
            base_measured = error_squared(
                captured[("f4-bf16" if narrow else "f2-linear") + "-output"], reference
            )
            bounded(
                baseline,
                base_measured,
                base_measured,
                reference[0].size + 3,
                np.float64,
                "baseline SSE",
            )
            for rank in (0, 1, 2):
                original_record = unique[(number, family, rank, "fp64")]
                original = read_arrays(
                    directory, original_record, f"{family}-rank{rank}-fp64.npz"
                )
                for format in FORMATS:
                    row = unique[(number, family, rank, format)]
                    arrays = (
                        original
                        if format == "fp64"
                        else read_arrays(
                            directory, row, f"{family}-rank{rank}-{format}.npz"
                        )
                    )
                    runtime, stored, temporary = audit_factors(
                        arrays, original, rank, format, outputs
                    )
                    work, ratios = audit_prediction(
                        inputs["source_fp32"],
                        inputs["codes"],
                        inputs["scales"],
                        arrays,
                        rank,
                        format,
                        inputs["inverse_energy"],
                        regions,
                        subtiles,
                    )
                    expected = {
                        "layer": native["layer"],
                        "input_arrays": family + "-input.npz",
                        "arithmetic_dtype": (
                            "torch.float64" if format == "fp64" else "torch.float32"
                        ),
                        "runtime_factor_bytes": runtime,
                        "stored_factor_bytes": stored,
                        "decoded_factor_temporary_bytes": temporary,
                        "source_residual_formation_scalars": inputs["codes"].size,
                        "spatial_weighting_multiplications": arrays[
                            "plane_energy"
                        ].size,
                        "nonfinite_region_estimates": 0,
                    }
                    match_fields(row, expected, "observer storage counters differ")
                    match_fields(row["work"], work, "observer work counters differ")
                    estimates[(number, family, rank, format)] = arrays[
                        "region_estimate"
                    ]
                    checks.append(
                        {
                            "operator": number,
                            "family": family,
                            "rank": rank,
                            "format": format,
                            "source_rounding_bound_fraction": input_ratio,
                            "rounding_bound_fractions": ratios,
                        }
                    )
    policies = read_arrays(campaign, report["policy_arrays"], "policies.npz")
    evaluated = audit_policies(
        report, policies, operators, estimates, baselines, candidates
    )
    summary = {
        "status": "pass",
        "campaign_report_sha256": digest(paths[0]),
        "source_commit": source_commit,
        "operator_input_containers_checked": 2 * len(operators),
        "observer_records_checked": len(checks),
        "region_estimates_checked": sum(value.size for value in estimates.values()),
        "policies_checked": len(evaluated),
        "flat_identity_entries_checked": identity_entries,
        "auditor_sha256": {
            name: digest(ROOT / "scripts" / name)
            for name in (
                "report_paired_error_observer.py",
                "paired_observer_audit.py",
                "paired_observer_policy_audit.py",
                "campaign_source_audit.py",
                "report_winograd_families.py",
                "winograd_selection_audit.py",
                "archive_selective_reference_evidence.py",
                "archive_statistics.py",
            )
        },
        "limitations": [
            "FP64 receiving-weight preparation and factors are recorded inputs, not independently rebuilt from the checkpoint",
            "Independent CPU source transforms, exact encodings/compact metadata, state arithmetic, grouping, labels, policies and counters; no native product replay",
            "Different reduction orders use explicit gamma_n rounding allowances, not bit equality or an accuracy certificate for the surrogate",
            "Saved region decisions are not modified full-graph execution, pristine holdout task quality, hardware timing or energy",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (
        ("summary.json", summary),
        ("checks.json", checks),
        ("policies.json", evaluated),
    ):
        (output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--source-probe", type=Path, required=True)
    parser.add_argument("--candidate-probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            generate(
                args.campaign, args.source_probe, args.candidate_probe, args.output
            )
        )
    )


if __name__ == "__main__":
    main()
