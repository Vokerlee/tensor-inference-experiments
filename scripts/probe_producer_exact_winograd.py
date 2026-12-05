"""Frozen producer-pixel/exact-transform gate with matched same-code controls."""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from producer_exact_controls import same_code_controls
from producer_exact_winograd import evaluate, prepare_source
from probe_spatial_digit_quality import error_record


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--post", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "producer_exact_winograd.py",
            "producer_exact_controls.py",
            "exact_dyadic_packing.py",
            "producer_grid.py",
            "producer_grid_winograd.py",
            "one_sided_post_precision.py",
            "winograd_input_encoding.py",
            "integer_winograd.py",
            "winograd_streaming.py",
            "winograd_precision_control.py",
            "winograd_error_observer.py",
            "winograd_reference.py",
            "spatial_affine_winograd.py",
            "spatial_digit_execution.py",
            "probe_spatial_affine_winograd.py",
            "probe_spatial_digit_quality.py",
            "regional_int8_quantization.py",
            "frozen_spatial_inputs.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    post = json.loads(args.post.read_text())
    assert post["status"] == "complete"
    precision_path = ROOT / post["precision_report"]
    assert digest(precision_path) == post["precision_report_sha256"]
    precision = json.loads(precision_path.read_text())
    assert precision["status"] == "complete"
    work = ROOT / precision["source_report"]
    assert digest(work) == precision["source_report_sha256"]
    previous = json.loads(args.previous.read_text()) if args.previous else None
    if previous is not None:
        assert previous["status"] == "complete" and previous[
            "post_report_sha256"
        ] == digest(args.post)
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        post_report=str(args.post.resolve().relative_to(ROOT)),
        post_report_sha256=digest(args.post),
        precision_report=str(precision_path.relative_to(ROOT)),
        precision_report_sha256=digest(precision_path),
        operators=[],
        limitations=[
            "Reused frozen6x6 captures; pixel cells are well-defined without missing spatial context, but no whole-tensor producer integration or new full-network trajectory is evaluated",
            "Patch-local counters include padded channels and repeated sampled regions; they are not whole-model unique traffic or simultaneous residency",
            "Candidate/common-K alignment may round source values when exponent spread exceeds six bits; no original-BF16 losslessness claim",
            "Same-code floating route is offline validation with no INT8 matrix-service count; no extra receiving product selects runtime work",
            "INT8 K256/N128 is a modeled execution contract; no native target throughput, memory-port or energy claim",
            "Integer source transforms and removal of the second quantizer are compared with established producer-grid/requantization controls; no novelty claim from combining known components alone",
        ],
    )
    if previous is not None:
        report.update(
            previous_report=str(args.previous.resolve().relative_to(ROOT)),
            previous_report_sha256=digest(args.previous),
        )
    save_report(output / "report.json", report)
    for index, (identity, data, weight, bias) in enumerate(operators(ROOT, work)):
        parent = next(
            o
            for o in post["operators"]
            if (o["capture"], o["layer"]) == (identity["capture"], identity["layer"])
        )
        old = next(
            o
            for o in precision["operators"]
            if (o["capture"], o["layer"]) == (identity["capture"], identity["layer"])
        )
        for key in ("source_arrays_sha256", "weight_fp32_sha256", "bias_fp32_sha256"):
            assert identity[key] == parent[key] == old[key]
        source = prepare_source(data["patches"], group=128)
        controls, right = same_code_controls(source, weight, bias)
        actual, groups = evaluate(source, right, bias)
        results = {
            "exact-producer-digits": dict(
                output=actual, groups=groups, validation_only=False
            ),
            **controls,
        }
        cases = []
        saved = {
            "producer-exponents": source.grid.exponents.numpy(),
            "common-exponents": source.exponents,
        }
        w8 = next(c for c in parent["cases"] if c["key"] == "a32639w8")
        for key, result in results.items():
            value = result["output"]
            metrics, per_region = error_record(value, data["reference_fp64"])
            saved[key + "-region-error-squared"] = per_region
            if "source_exponent_values" in result:
                saved[key + "-exponents"] = result["source_exponent_values"]
            for new, prior_group in zip(result["groups"], w8["groups"]):
                assert (
                    new["weight_codes"] == prior_group["weight_codes"]
                    and new["weight_steps"] == prior_group["weight_steps"]
                )
            cases.append(
                dict(
                    key=key,
                    validation_only=result["validation_only"],
                    metrics=metrics,
                    groups=result["groups"],
                    output_identity=array_identity(value),
                    **(
                        {"statistics": result["statistics"]}
                        if "statistics" in result
                        else {}
                    ),
                )
            )
        previous_checked = False
        if previous is not None:
            prior = next(
                o
                for o in previous["operators"]
                if (o["capture"], o["layer"])
                == (identity["capture"], identity["layer"])
            )
            assert prior["producer"] == source.statistics
            current = {c["key"]: c for c in cases}
            assert all(current[c["key"]] == c for c in prior["cases"])
            old_path = ROOT / prior["arrays"]
            assert digest(old_path) == prior["arrays_sha256"]
            with np.load(old_path, allow_pickle=False) as archive:
                for key in archive.files:
                    np.testing.assert_array_equal(saved[key], archive[key])
            previous_checked = True
        path = output / f"operator{index:03d}.npz"
        np.savez_compressed(path, **saved)
        difference = error_record(actual, controls["producer-float"]["output"])[0]
        bf16_metrics, _ = error_record(data["f2-bf16-output"], data["reference_fp64"])
        report["operators"].append(
            dict(
                **identity,
                producer=source.statistics,
                cases=cases,
                candidate_vs_same_code_float=difference,
                candidate_same_code_float_identical=bool(
                    np.array_equal(actual, controls["producer-float"]["output"])
                ),
                previous_cases_replayed=previous_checked,
                post_controls=[
                    dict(
                        key=c["key"],
                        metrics=c["metrics"],
                        issued_vectors=sum(g["issued_vectors"] for g in c["groups"]),
                    )
                    for c in parent["cases"]
                ],
                old_post_controls=[
                    dict(
                        key=c["key"],
                        metrics=c["metrics"],
                        issued_vectors=sum(g["issued_vectors"] for g in c["groups"]),
                    )
                    for c in old["cases"]
                ],
                inherited_bf16_metrics=bf16_metrics,
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
            )
        )
        save_report(output / "report.json", report)
        print(
            f"operator {index}: {identity['layer']}, producer/exact and six matched controls",
            flush=True,
        )
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
