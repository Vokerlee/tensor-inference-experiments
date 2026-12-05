"""Frozen operator test of live source-clipping scores and actual digit work."""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from exact_dyadic_packing import normalize_integer
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from probe_spatial_digit_quality import error_record
from producer_clip_scores import POLICIES, prepare_diagonal, select, table
from producer_exact_winograd import execute_codes, prepare_grid
from winograd_precision_control import coefficients


ROOT = Path(__file__).resolve().parents[1]


def run_case(scores, policy, right, bias):
    grid, choice, stats = select(scores, policy)
    source = prepare_grid(grid)
    expanded = np.broadcast_to(source.exponents[None], (16, *source.exponents.shape))
    codes, exponents, trim_stats = normalize_integer(source.codes, expanded)
    output, groups = execute_codes(codes, exponents, right, bias)
    return (
        output,
        choice,
        dict(
            policy=policy,
            selection=stats,
            source=source.statistics,
            trim=trim_stats,
            groups=groups,
            output_identity=array_identity(output),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--producer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "producer_clip_scores.py",
            "producer_exact_winograd.py",
            "producer_grid.py",
            "producer_grid_winograd.py",
            "winograd_input_encoding.py",
            "exact_dyadic_packing.py",
            "one_sided_post_precision.py",
            "winograd_precision_control.py",
            "winograd_error_observer.py",
            "winograd_reference.py",
            "integer_winograd.py",
            "winograd_streaming.py",
            "spatial_affine_winograd.py",
            "spatial_digit_execution.py",
            "probe_spatial_digit_quality.py",
            "probe_spatial_affine_winograd.py",
            "regional_int8_quantization.py",
            "frozen_spatial_inputs.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.producer.read_text())
    assert source["status"] == "complete"
    precision_path = ROOT / source["precision_report"]
    assert digest(precision_path) == source["precision_report_sha256"]
    precision = json.loads(precision_path.read_text())
    work = ROOT / precision["source_report"]
    assert digest(work) == precision["source_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        producer_report=str(args.producer.resolve().relative_to(ROOT)),
        producer_report_sha256=digest(args.producer),
        operators=[],
        limitations=[
            "Same frozen48 operators, not fresh full-network or held-out quality.",
            "All candidate objectives are calculated offline for comparison; only the declared policy objective is charged in the logical deployed ledger.",
            "Prepared weight diagonal is not a full covariance, downstream sensitivity or error bound; spatial borders and W8 reconstruction are not modeled in that score.",
            "Observed values, current candidate quantization and cheap scalar/tree scores select ranges; no receiving GEMM or calibration activation selects a mode.",
            "Patch-local statistics/padded128 groups are not whole-source unique traffic; fanout, source buffering, metadata and throughput remain required.",
            "INT8 K256/N128 is a modeled proposed contract; no native chip timing or energy is measured.",
        ],
    )
    save_report(output / "report.json", report)
    for index, (identity, data, weight, bias) in enumerate(operators(ROOT, work)):
        parent = next(
            o
            for o in source["operators"]
            if (o["capture"], o["layer"]) == (identity["capture"], identity["layer"])
        )
        assert all(parent[k] == v for k, v in identity.items())
        baseline = next(c for c in parent["cases"] if c["key"] == "exact-producer-trim")
        diagonal = prepare_diagonal(weight)
        scores = table(data["patches"], diagonal)
        _, right = coefficients(data["patches"], weight)
        arrays = dict(
            base_exponents=scores.base_exponents,
            source_scores=scores.scores,
            diagonal_scores=scores.weighted_scores,
            candidate_valid=scores.valid,
            weight_diagonal=diagonal,
        )
        cases = []
        for policy in POLICIES:
            values, choice, case = run_case(scores, policy, right, bias)
            metrics, errors = error_record(values, data["reference_fp64"])
            case.update(key=policy, metrics=metrics)
            arrays[policy + "-choices"] = choice
            arrays[policy + "-region-error-squared"] = errors
            if policy == "absmax":
                assert (
                    case["groups"] == baseline["groups"]
                    and case["output_identity"] == baseline["output_identity"]
                    and metrics == baseline["metrics"]
                )
                assert case["source"] == parent["producer"]
            for record, old in zip(case["groups"], baseline["groups"]):
                assert (
                    record["weight_codes"] == old["weight_codes"]
                    and record["weight_steps"] == old["weight_steps"]
                )
            cases.append(case)
        path = output / f"operator{index:03d}.npz"
        np.savez_compressed(path, **arrays)
        report["operators"].append(
            dict(
                **identity,
                cases=cases,
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
                absmax_replayed=True,
                original_source_controls=parent["post_controls"],
            )
        )
        save_report(output / "report.json", report)
        print(
            f"operator {index}: {identity['layer']}, five source controls", flush=True
        )
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
