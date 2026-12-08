"""Source-only affine range screen on deterministic existing frozen operators.

No numerical receiving product or whole network executes. Source SSE and support
are opportunity evidence, not final quality, physical bytes, timing or energy.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from coherent_affine_pair import encode as affine
from coherent_affine_range import observe
from coherent_pair_quantization import encode as symmetric
from complex_winograd import ORBITS, scheme
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("zero", "midpoint", "mean", "joint")
SOURCES = (
    Path(__file__).name,
    "coherent_affine_pair.py",
    "coherent_affine_range.py",
    "coherent_pair_quantization.py",
    "complex_winograd.py",
    "frozen_spatial_inputs.py",
    "experiment_evidence.py",
    "array_evidence_audit.py",
    "winograd_reference.py",
)


def row_sse(source, codes, steps, centers=None):
    shifts = (
        np.zeros((len(source), 2), np.float64)
        if centers is None
        else centers.astype(np.float64)
    )
    real = (codes[0].astype(np.float64) + shifts[:, 0, None]) * steps.astype(
        np.float64
    )[:, None]
    imag = (codes[1].astype(np.float64) + shifts[:, 1, None]) * steps.astype(
        np.float64
    )[:, None]
    return (
        np.square(real - source.real.astype(np.float64))
        + np.square(imag - source.imag.astype(np.float64))
    ).sum(axis=-1)


def screen(source):
    baseline = symmetric(source, "sum-aware", sign=-1)
    summaries = observe(source, -1)
    base_sse = row_sse(source, baseline.codes, baseline.steps)
    cases = {}
    result = dict(
        source_identity=array_identity(source),
        ranges=[asdict(v) for v in summaries],
        continuous_optimal_radii=[v.continuous_radius() for v in summaries],
        component_midpoint_radii=[
            max(
                (v.r_max - v.r_min) / 2,
                (v.v_max - v.v_min) / 2,
                abs(v.z_min - (v.r_min + v.r_max + v.v_min + v.v_max) / 2),
                abs(v.z_max - (v.r_min + v.r_max + v.v_min + v.v_max) / 2),
            )
            for v in summaries
        ],
        baseline=dict(
            steps=baseline.steps.tolist(),
            source_sse=base_sse.tolist(),
            code_identities=[array_identity(c) for c in baseline.codes],
            live_form_rows=sum(
                int(np.count_nonzero(np.any(c != 0, axis=-1))) for c in baseline.codes
            ),
            nonzero_constant_form_rows=sum(
                int(
                    np.count_nonzero(
                        (c.min(axis=-1) == c.max(axis=-1)) & (c[:, 0] != 0)
                    )
                )
                for c in baseline.codes
            ),
        ),
        cases=cases,
    )
    for method in METHODS:
        encoded = affine(source, method=method, sign=-1)
        errors = row_sse(source, encoded.codes, encoded.steps, encoded.centers)
        cases[method] = dict(
            source_sse=errors.tolist(),
            steps=encoded.steps.tolist(),
            centers=encoded.centers.tolist(),
            exponents=[p["exponent"] for p in encoded.plans],
            scalar_checks=[p["scalar_candidate_checks"] for p in encoded.plans],
            work=encoded.work,
            code_identities=[array_identity(c) for c in encoded.codes],
            live_form_rows=sum(
                int(np.count_nonzero(np.any(c != 0, axis=-1))) for c in encoded.codes
            ),
            finer_than_legacy_rows=int(
                np.count_nonzero(encoded.steps < baseline.steps)
            ),
            at_most_half_legacy_step_rows=int(
                np.count_nonzero(encoded.steps <= baseline.steps / 2)
            ),
        )
    # Explicit pre-encoding scalar fallback: only a finer planned POT scale
    # replaces the existing arbitrary scale. Source error itself never selects.
    use = np.asarray(cases["joint"]["steps"], np.float64) < baseline.steps
    cases["joint-finer-only"] = dict(
        source_sse=np.where(use, cases["joint"]["source_sse"], base_sse).tolist(),
        selected_rows=int(np.count_nonzero(use)),
        limitations="Offline source comparison of a scalar step condition; complete receiving work/admission not executed.",
    )
    return result


def summarize(records):
    baseline_sse = 0.0
    rows = 0
    constant = 0
    baseline_live = 0
    radius_ratios = []
    methods = {
        method: dict(
            source_sse=0.0,
            live_form_rows=0,
            nonzero_center_components=0,
            scalar_checks=0,
            maximum_scalar_checks=0,
            finer_than_legacy_rows=0,
        )
        for method in METHODS
    }
    joint_extra_midpoint = joint_extra_mean = 0
    joint_radius = midpoint_radius = 0.0
    for record in records:
        for group in record["groups"]:
            baseline_sse += sum(group["baseline"]["source_sse"])
            rows += len(group["baseline"]["steps"])
            constant += group["baseline"]["nonzero_constant_form_rows"]
            baseline_live += group["baseline"]["live_form_rows"]
            radius_ratios.extend(
                a / b
                for a, b in zip(
                    group["continuous_optimal_radii"],
                    group["component_midpoint_radii"],
                    strict=True,
                )
                if b > 0
            )
            joint_radius += sum(group["continuous_optimal_radii"])
            midpoint_radius += sum(group["component_midpoint_radii"])
            joint_extra_midpoint += sum(
                a < b
                for a, b in zip(
                    group["cases"]["joint"]["exponents"],
                    group["cases"]["midpoint"]["exponents"],
                    strict=True,
                )
            )
            joint_extra_mean += sum(
                a < b
                for a, b in zip(
                    group["cases"]["joint"]["exponents"],
                    group["cases"]["mean"]["exponents"],
                    strict=True,
                )
            )
            for method in METHODS:
                case = group["cases"][method]
                total = methods[method]
                total["source_sse"] += sum(case["source_sse"])
                total["live_form_rows"] += case["live_form_rows"]
                total["nonzero_center_components"] += case["work"][
                    "nonzero_center_components"
                ]
                total["scalar_checks"] += sum(case["scalar_checks"])
                total["maximum_scalar_checks"] = max(
                    total["maximum_scalar_checks"], max(case["scalar_checks"])
                )
                total["finer_than_legacy_rows"] += case["finer_than_legacy_rows"]
    return dict(
        rows=rows,
        baseline_source_sse=baseline_sse,
        baseline_live_form_rows=baseline_live,
        methods=methods,
        exact_grid_nonzero_constant_form_rows_upper_bound=constant,
        joint_finer_than_midpoint_rows=joint_extra_midpoint,
        joint_finer_than_mean_rows=joint_extra_mean,
        summed_continuous_joint_radius=joint_radius,
        summed_continuous_midpoint_radius=midpoint_radius,
        continuous_joint_to_midpoint_radius_quantiles=(
            dict(
                zip(
                    ("min", "p10", "median", "p90", "max"),
                    np.quantile(radius_ratios, [0, 0.1, 0.5, 0.9, 1]).tolist(),
                    strict=True,
                )
            )
            if radius_ratios
            else {}
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads(args.parent.read_text())
    if parent["status"] != "complete":
        raise ValueError("complete existing frozen work parent required")
    work = ROOT / parent["work_report"]
    if digest(work) != parent["work_report_sha256"]:
        raise ValueError("frozen work identity changed")
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="running",
        **provenance,
        parent_report=str(args.parent.resolve().relative_to(ROOT)),
        parent_sha256=digest(args.parent),
        selection="First12 unique(capture,input_channels,output_channels) in original frozen work order; no quality-based selection.",
        operators=[],
        limitations=[
            "Source-only current range/code screen on reused frozen operators; no receiving matmul, modified full forward, task acceptance, target timing or energy.",
            "Affine reconstruction uses coded-weight sums. Mean is a matched source control, NOT a reproduction of CentriQ original-weight correction/rotation/percentiles.",
            "Scalar FP64 interval/mean reference is not an implemented physical controller. Observer, center metadata, four possible vector corrections and actual packed transactions must be paid.",
            "Power-of-two controls do not exhaust arbitrary-scale centering; continuous radii provide a separate optimistic geometric comparison, not a neural error bound.",
            "Nonzero constant code forms bound possible exact-grid zero elisions before representability, correction or finite-service costs; it is not an issued-vector saving.",
            "No new model, capture or output tensor archive.",
        ],
    )
    seen = set()
    maps = scheme()
    for identity, data, weight, _ in operators(ROOT, work):
        key = (identity["capture"], data["patches"].shape[1], len(weight))
        if key in seen:
            continue
        seen.add(key)
        if len(result["operators"]) == 12:
            break
        values = (
            (
                maps.input
                @ torch.from_numpy(data["patches"]).to(torch.complex64)
                @ maps.input.t()
            )
            .permute(2, 3, 0, 1)
            .contiguous()
            .numpy()
        )
        record = dict(
            **identity,
            shape=list(data["patches"].shape),
            outputs=len(weight),
            groups=[],
        )
        for start in range(0, values.shape[-1], 256):
            for i, j, pair in ORBITS:
                if pair == (i, j):
                    continue
                record["groups"].append(
                    dict(
                        channel_start=start,
                        orbit=[i, j],
                        **screen(values[i, j, :, start : start + 256]),
                    )
                )
        result["operators"].append(record)
        save_report(args.output / "report.json", result)
        print(
            "AFFINE_SOURCE_OPERATOR",
            len(result["operators"]),
            identity["capture"],
            identity["layer"],
            flush=True,
        )
    result["summary"] = summarize(result["operators"])
    result["status"] = "complete"
    save_report(args.output / "report.json", result)
    print("AFFINE_SOURCE_SUMMARY", json.dumps(result["summary"]), flush=True)


if __name__ == "__main__":
    main()
