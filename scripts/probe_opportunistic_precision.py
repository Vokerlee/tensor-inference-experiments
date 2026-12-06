"""Execute global-threshold sparse A9 refinement over a matched A8 baseline."""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from activation_high_correction import multiply
from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from opportunistic_precision import select_refinement
from probe_activation_high_correction import encoded_weights
from probe_spatial_digit_quality import error_record
from winograd_error_observer import restore_products, subtile_inputs
from winograd_precision_control import encode


ROOT = Path(__file__).resolve().parents[1]
POLICIES = (
    ("fixed8", 8, 0),
    ("fixed9", 9, 0),
    *((f"adaptive9-s{t}", 0, t) for t in (1, 2, 4, 8)),
)
SOURCES = (
    "probe_opportunistic_precision.py",
    "opportunistic_precision.py",
    "activation_high_correction.py",
    "probe_activation_high_correction.py",
    "probe_spatial_digit_quality.py",
    "frozen_spatial_inputs.py",
    "one_sided_post_precision.py",
    "winograd_precision_control.py",
    "winograd_error_observer.py",
    "winograd_reference.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def execute_policy(encodings, weights, bias, policy, saved):
    name, bits, threshold = policy
    accumulated = None
    groups = []
    for g, ((coarse, fine), (weight, weight_step)) in enumerate(
        zip(encodings, weights, strict=True)
    ):
        if bits:
            source = coarse if bits == 8 else fine
            precision = np.full(source.steps.shape, bits, np.uint8)
            statistics = dict(
                refined_rows=(
                    int(np.any(source.codes != 0, axis=-1).sum()) if bits == 9 else 0
                )
            )
        else:
            source = select_refinement(coarse, fine, threshold=threshold)
            precision = source.precision
            statistics = source.statistics
        values, work = multiply(source.codes, weight, threshold=threshold)
        oracle = (source.codes.astype(np.float64) @ weight.astype(np.float64)).astype(
            np.int32
        )
        np.testing.assert_array_equal(
            values.view(np.uint32), oracle.astype(np.float32).view(np.uint32)
        )
        if not bits:
            assert work["matrix_high_vectors"] == 0
        partial = values * source.steps[:, :, None]
        partial = partial * weight_step[:, None, :]
        assert np.isfinite(partial).all()
        accumulated = partial if accumulated is None else accumulated + partial
        saved[f"{name}_g{g}_precision"] = precision
        groups.append(
            dict(
                channel_start=g * 256,
                source_codes=array_identity(source.codes),
                source_steps=array_identity(source.steps),
                precision_identity=array_identity(precision),
                integer_output_identity=array_identity(oracle),
                fp32_group_identity=array_identity(values),
                selection=statistics,
                **work,
            )
        )
    output = restore_products(torch.from_numpy(accumulated), 2).numpy()
    if bias is not None:
        output += bias[None, :, None, None]
    assert np.isfinite(output).all()
    return output, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads(args.source.read_text())
    coverage = json.loads(args.coverage.read_text())
    assert parent["status"] == coverage["status"] == "complete" and coverage[
        "source_report_sha256"
    ] == digest(args.source)
    precision_path = ROOT / parent["precision_report"]
    assert digest(precision_path) == parent["precision_report_sha256"]
    precision = json.loads(precision_path.read_text())
    work_path = ROOT / precision["source_report"]
    assert digest(work_path) == precision["source_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        coverage_report=str(args.coverage.resolve().relative_to(ROOT)),
        coverage_report_sha256=digest(args.coverage),
        operators=[],
        limitations=[
            "Old48 frozen operators/cached weights, not new inputs or full-network inference.",
            "A9 refinement uses one global current-degree threshold per policy, no offline per-layer fitting or additional selector matrix multiplication.",
            "Every adaptive row uses one LOW array vector; sparse corrections, W8 row reads, encoding trials, cache/state and VPU scheduling remain additional.",
            "Reference materializes both encodings and whole arrays; proposed lazy fallback encoding/streaming is not implemented or timed here.",
            "Source-error reduction or fewer matrix vectors does not establish final-network quality, energy, physical throughput or novelty.",
        ],
    )
    save_report(output / "report.json", report)
    for index, (identity, data, weight, bias) in enumerate(operators(ROOT, work_path)):
        old = parent["operators"][index]
        control = precision["operators"][index]
        screen = coverage["operators"][index]
        assert (
            (identity["capture"], identity["layer"])
            == (old["capture"], old["layer"])
            == (control["capture"], control["layer"])
            == (screen["capture"], screen["layer"])
        )
        for key in ("source_arrays_sha256", "weight_fp32_sha256", "bias_fp32_sha256"):
            assert identity[key] == old[key]
        coefficients = subtile_inputs(torch.from_numpy(data["patches"]), 2).numpy()
        historic = next(c for c in old["cases"] if c["key"] == "exact-producer-trim")
        weights = encoded_weights(weight, historic["groups"])
        encodings = []
        for g, first in enumerate(range(0, coefficients.shape[-1], 256)):
            pair = tuple(
                encode(coefficients[:, :, first : first + 256], b) for b in (8, 9)
            )
            for b, encoding in zip((8, 9), pair):
                golden = next(c for c in control["cases"] if c["key"] == f"a{b}w8")[
                    "groups"
                ][g]
                assert array_identity(encoding.codes) == golden["source_codes"]
                assert array_identity(encoding.steps) == golden["source_steps"]
            encodings.append(pair)
        cases = []
        saved = {}
        for policy in POLICIES:
            name, bits, threshold = policy
            values, groups = execute_policy(encodings, weights, bias, policy, saved)
            metrics, region_error = error_record(values, data["reference_fp64"])
            saved[name + "_region_error_squared"] = region_error
            if bits:
                golden = next(c for c in control["cases"] if c["key"] == f"a{bits}w8")
                assert metrics == golden["metrics"]
            case = dict(
                name=name,
                metrics=metrics,
                output_identity=array_identity(values),
                groups=groups,
            )
            for key in (
                "issued_vectors",
                "matrix_low_vectors",
                "matrix_high_vectors",
                "sparse_correction_vectors",
                "padded_vector_correction_steps",
                "rhs_row_read_bytes",
            ):
                case[key] = sum(g[key] for g in groups)
            if not bits:
                assert case["matrix_high_vectors"] == 0
                raw = next(c for c in cases if c["name"] == "fixed8")
                assert case["issued_vectors"] == raw["issued_vectors"]
                predicted = [
                    next(r for r in g["routes"] if r["threshold"] == threshold)
                    for g in next(c for c in screen["cases"] if c["name"] == "a9")[
                        "groups"
                    ]
                ]
                assert case["sparse_correction_vectors"] == sum(
                    r["eligible_high_vectors"] for r in predicted
                )
                assert case["padded_vector_correction_steps"] == sum(
                    r["padded_vector_steps"] for r in predicted
                )
            cases.append(case)
        path = output / f"operator{index:03d}.npz"
        np.savez_compressed(path, **saved)
        report["operators"].append(
            dict(
                **identity,
                cases=cases,
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
                inherited_producer_h6_metrics=historic["metrics"],
                inherited_bf16_metrics=old["inherited_bf16_metrics"],
            )
        )
        if (index + 1) % 12 == 0:
            save_report(output / "report.json", report)
        print(
            json.dumps(
                dict(
                    operator=index,
                    layer=identity["layer"],
                    elapsed_seconds=time.monotonic() - start,
                )
            ),
            flush=True,
        )
    assert len(report["operators"]) == 48
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - start,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
