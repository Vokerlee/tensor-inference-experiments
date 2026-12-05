"""Executed strong one-sided post-transform controls on pinned frozen operators."""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from one_sided_post_precision import CASES, evaluate
from probe_spatial_digit_quality import error_record
from winograd_precision_control import coefficients


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", type=Path, required=True)
    parser.add_argument("--regional-wide", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "one_sided_post_precision.py",
            "winograd_precision_control.py",
            "winograd_error_observer.py",
            "winograd_reference.py",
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
    precision = json.loads(args.precision.read_text())
    wide = json.loads(args.regional_wide.read_text())
    assert precision["status"] == wide["status"] == "complete" and wide[
        "precision_report_sha256"
    ] == digest(args.precision)
    work = ROOT / precision["source_report"]
    assert digest(work) == precision["source_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        precision_report=str(args.precision.resolve().relative_to(ROOT)),
        precision_report_sha256=digest(args.precision),
        regional_wide_report=str(args.regional_wide.resolve().relative_to(ROOT)),
        regional_wide_report_sha256=digest(args.regional_wide),
        operators=[],
        limitations=[
            "Balanced radix256 uses full signed INT8 including minus128; the symmetric32639 limit is not full INT16 precision",
            "Actual one-sided digit products and work counts; additional exact wide products are offline validation, never runtime policy work",
            "Two INT8 dot terms need shifts/recombination, FP32 scaling/inverse and prepared bank representation; no target cycle or energy result",
            "Reused frozen operator inputs, not final-network or held-out quality; no wider codec/lifetime/controller implementation",
            "Existing symmetric-INT8 and radix128 executor/packet guards remain unchanged",
        ],
    )
    save_report(output / "report.json", report)
    for index, (identity, data, weight, bias) in enumerate(operators(ROOT, work)):
        old = next(
            o
            for o in precision["operators"]
            if (o["capture"], o["layer"]) == (identity["capture"], identity["layer"])
        )
        regional = next(
            o
            for o in wide["operators"]
            if (o["capture"], o["layer"]) == (identity["capture"], identity["layer"])
        )
        for key in ("source_arrays_sha256", "weight_fp32_sha256", "bias_fp32_sha256"):
            assert identity[key] == old[key] == regional[key]
        left, right = coefficients(data["patches"], weight)
        cases = []
        saved = {}
        for key, limits in CASES.items():
            actual, groups = evaluate(left, right, bias, key)
            metrics, regions = error_record(actual, data["reference_fp64"])
            saved[key + "-region-error-squared"] = regions
            oldkey = "a8w8" if limits[0] == 127 else "a10w8"
            parent = next(c for c in old["cases"] if c["key"] == oldkey)
            for new, previous in zip(groups, parent["groups"]):
                if limits[0] == 127:
                    assert (
                        new["source_codes"] == previous["source_codes"]
                        and new["source_steps"] == previous["source_steps"]
                    )
                else:
                    assert (
                        new["weight_codes"] == previous["weight_codes"]
                        and new["weight_steps"] == previous["weight_steps"]
                    )
            cases.append(
                dict(
                    key=key,
                    source_code_limit=limits[0],
                    weight_code_limit=limits[1],
                    output_identity=array_identity(actual),
                    metrics=metrics,
                    groups=groups,
                )
            )
        path = output / f"operator{index:03d}.npz"
        np.savez_compressed(path, **saved)
        report["operators"].append(
            dict(
                **identity,
                cases=cases,
                post_controls=[
                    dict(key=c["key"], metrics=c["metrics"]) for c in old["cases"]
                ],
                regional_controls=[
                    dict(activation_bits=c["activation_bits"], metrics=c["metrics"])
                    for c in regional["cases"]
                ],
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
            )
        )
        save_report(output / "report.json", report)
        print(
            f"operator {index}: {identity['layer']}, one-sided wide controls executed",
            flush=True,
        )
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
