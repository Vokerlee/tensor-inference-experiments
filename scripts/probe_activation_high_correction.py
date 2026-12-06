"""Execute sparse activation corrections with cached frozen W8 and local outputs."""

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
from headroom_window_probe import source, transformed
from one_sided_post_precision import encode_limit
from probe_spatial_digit_quality import error_record
from producer_exact_winograd import tile_major
from winograd_error_observer import restore_products
from winograd_headroom_policy import reconcile
from winograd_reference import transform_weights, transforms


ROOT = Path(__file__).resolve().parents[1]
HEADROOMS = (0, 1, 2, 6)
THRESHOLDS = (0, 1, 2, 4, 8)
SOURCES = (
    "probe_activation_high_correction.py",
    "activation_high_correction.py",
    "headroom_window_probe.py",
    "winograd_headroom_policy.py",
    "producer_headroom_headers.py",
    "producer_grid.py",
    "producer_exact_winograd.py",
    "producer_grid_winograd.py",
    "winograd_input_encoding.py",
    "exact_dyadic_packing.py",
    "one_sided_post_precision.py",
    "probe_spatial_digit_quality.py",
    "frozen_spatial_inputs.py",
    "winograd_reference.py",
    "winograd_error_observer.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def encoded_weights(weight, old_groups):
    coefficients = transform_weights(
        torch.from_numpy(weight), transforms(2, dtype=torch.float32)
    ).numpy()
    result = []
    for group, first in enumerate(range(0, weight.shape[1], 256)):
        encoding = encode_limit(
            coefficients[:, first : first + 256].transpose(0, 2, 1), 127
        )
        codes = encoding.codes.transpose(0, 2, 1)
        assert array_identity(codes) == old_groups[group]["weight_codes"]
        assert array_identity(encoding.steps) == old_groups[group]["weight_steps"]
        result.append((codes.astype(np.int8), encoding.steps))
    return result


def execute(codes, exponents, weights, bias, old_groups=None):
    accumulated = [None for _ in THRESHOLDS]
    groups = []
    for g, (weight, steps) in enumerate(weights):
        first = g * 256
        left = codes[:, :, first : first + weight.shape[1]]
        # Offline independent integer-dot oracle; never a deployed selector.
        oracle = (left.astype(np.float64) @ weight.astype(np.float64)).astype(np.int32)
        if old_groups is not None:
            assert array_identity(oracle) == old_groups[g]["integer_output_identity"]
        records = []
        for index, threshold in enumerate(THRESHOLDS):
            value, work = multiply(left, weight, threshold=threshold)
            np.testing.assert_array_equal(
                value.view(np.uint32), oracle.astype(np.float32).view(np.uint32)
            )
            partial = np.ldexp(value, exponents[:, :, g, None]) * steps[:, None, :]
            assert np.isfinite(partial).all()
            accumulated[index] = (
                partial if accumulated[index] is None else accumulated[index] + partial
            )
            records.append(dict(**work, fp32_output_identity=array_identity(value)))
        assert len({r["fp32_output_identity"]["sha256"] for r in records}) == 1
        groups.append(
            dict(
                channel_start=first,
                integer_oracle_identity=array_identity(oracle),
                source_code_identity=array_identity(left),
                source_exponent_identity=array_identity(exponents[:, :, g]),
                weight_code_identity=array_identity(weight),
                weight_step_identity=array_identity(steps),
                routes=records,
            )
        )
    outputs = []
    for values in accumulated:
        result = restore_products(torch.from_numpy(values), 2).numpy()
        if bias is not None:
            result += bias[None, :, None, None]
        assert np.isfinite(result).all()
        outputs.append(result)
    assert all(
        np.array_equal(outputs[0].view(np.uint32), x.view(np.uint32))
        for x in outputs[1:]
    )
    return outputs[0], groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--counts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads(args.source.read_text())
    counts = json.loads(args.counts.read_text())
    assert parent["status"] == counts["status"] == "complete"
    source_probe = ROOT / counts["source_report"]
    assert digest(source_probe) == counts["source_report_sha256"]
    source_record = json.loads(source_probe.read_text())
    assert source_record["source_report_sha256"] == digest(args.source)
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
        count_report=str(args.counts.resolve().relative_to(ROOT)),
        count_report_sha256=digest(args.counts),
        headrooms=list(HEADROOMS),
        thresholds=list(THRESHOLDS),
        operators=[],
        limitations=[
            "Reuses 48 old frozen operators and cached weights; no new model/input, full-network trajectory or hardware timing.",
            "All source/code/weight/output arrays and sparse lists are offline numerical reference buffers, not a local-memory execution schedule.",
            "Source headroom is a fixed control, not a fitted per-layer precision policy; every tested route preserves that control operator.",
            "Independent binary64 group products validate arithmetic offline only; the deployed runtime selector uses digit presence/degree without another matrix product.",
            "VPU issue rates, conversions, packet queues, operand banking and total energy require separate schedules.",
        ],
    )
    save_report(output / "report.json", report)
    for index, (identity, data, weight, bias) in enumerate(operators(ROOT, work_path)):
        old = parent["operators"][index]
        projected = counts["operators"][index]
        assert (
            (identity["capture"], identity["layer"])
            == (old["capture"], old["layer"])
            == (projected["capture"], projected["layer"])
        )
        for key in ("source_arrays_sha256", "weight_fp32_sha256", "bias_fp32_sha256"):
            assert identity[key] == old[key]
        patches = data["patches"]
        grid, _, source_codes, metadata, _ = source(patches)
        assert array_identity(grid.codes.numpy()) == old["producer"]["producer_codes"]
        assert (
            array_identity(grid.exponents.numpy())
            == old["producer"]["producer_exponents"]
        )
        historic = next(c for c in old["cases"] if c["key"] == "exact-producer-trim")
        prepared = encoded_weights(weight, historic["groups"])
        cases = []
        saved = {}
        for h in HEADROOMS:
            aligned, e = reconcile(source_codes, metadata[3], h)
            codes, exponents = transformed(aligned, e)
            codes = tile_major(codes, len(patches), planes=True)
            exponents = tile_major(exponents, len(patches), planes=True)
            values, groups = execute(
                codes, exponents, prepared, bias, historic["groups"] if h == 6 else None
            )
            metrics, region_error = error_record(values, data["reference_fp64"])
            if h == 6:
                assert array_identity(values) == historic["output_identity"]
                assert metrics == historic["metrics"]
            routes = []
            projection = next(
                c for c in projected["cases"] if c["key"] == f"fixed-h{h}"
            )
            for t, threshold in enumerate(THRESHOLDS):
                costs = [g["routes"][t] for g in groups]
                route = dict(threshold=threshold)
                for key in (
                    "matrix_low_vectors",
                    "matrix_high_vectors",
                    "issued_vectors",
                    "sparse_correction_vectors",
                    "padded_vector_correction_steps",
                    "rhs_row_read_bytes",
                ):
                    route[key] = sum(c[key] for c in costs)
                route["maximum_sparse_coefficient"] = max(
                    c["maximum_sparse_coefficient"] for c in costs
                )
                if threshold == 0:
                    assert route["issued_vectors"] == projection["matrix_vectors"]
                else:
                    prior = next(
                        c
                        for c in projection["sparse_high"]
                        if c["threshold"] == threshold
                    )
                    assert route["issued_vectors"] == prior["remaining_matrix_vectors"]
                    assert (
                        route["sparse_correction_vectors"]
                        == prior["removed_high_matrix_vectors"]
                    )
                    for key in ("padded_vector_correction_steps", "rhs_row_read_bytes"):
                        assert route[key] == prior[key]
                    assert (
                        route["maximum_sparse_coefficient"]
                        == prior["maximum_correction_coefficient"]
                    )
                routes.append(route)
            saved[f"h{h}_region_error_squared"] = region_error
            cases.append(
                dict(
                    headroom=h,
                    metrics=metrics,
                    output_identity=array_identity(values),
                    groups=groups,
                    routes=routes,
                    all_route_group_outputs_bit_identical=True,
                    all_route_final_outputs_bit_identical=True,
                    historical_h6_identity_match=h == 6,
                )
            )
        path = output / f"operator{index:03d}.npz"
        np.savez_compressed(path, **saved)
        report["operators"].append(
            dict(
                **identity,
                cases=cases,
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
                inherited_post8=old["old_post_controls"][0],
                inherited_bf16=old["inherited_bf16_metrics"],
            )
        )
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
