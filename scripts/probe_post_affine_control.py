"""Execute strong current-range affine8 comparators on frozen post-F2 sources."""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from post_affine_control import encode as affine_encode, multiply
from probe_activation_high_correction import encoded_weights
from probe_opportunistic_precision import SOURCES as OLD_SOURCES, execute_policy
from probe_spatial_digit_quality import error_record
from winograd_error_observer import restore_products, subtile_inputs
from winograd_precision_control import encode


ROOT = Path(__file__).resolve().parents[1]
MODES = ("free-offset8", "zero-point8")
SOURCES = tuple(
    dict.fromkeys(
        (
            "probe_post_affine_control.py",
            "post_affine_control.py",
            "producer_affine_quant.py",
            *OLD_SOURCES,
        )
    )
)


def affine_policy(coefficients, weights, bias, mode, saved):
    accumulated = None
    groups = []
    for g, (weight, weight_step) in enumerate(weights):
        source = coefficients[:, :, g * 256 : (g + 1) * 256]
        encoding = affine_encode(source, mode=mode)
        part, integer, merged, sums, counts = multiply(encoding, weight)
        record = dict(
            channel_start=g * 256,
            source_codes=array_identity(encoding.codes),
            source_steps=array_identity(encoding.steps),
            integer_output_identity=array_identity(integer),
            prepared_weight_sums=array_identity(sums),
            fp32_source_retirement_identity=array_identity(part),
            **counts,
        )
        saved[f"{mode}_g{g}_steps"] = encoding.steps
        if encoding.centers is not None:
            record["source_centers"] = array_identity(encoding.centers)
            record["merged_integer_output_identity"] = array_identity(merged)
            saved[f"{mode}_g{g}_centers"] = encoding.centers
            unsigned = np.rint(source / encoding.steps[..., None]) + (
                128 - encoding.centers[..., None]
            )
            clipped = np.sum((unsigned < 0) | (unsigned > 255), axis=-1).astype(
                np.uint16
            )
            saved[f"{mode}_g{g}_clipped_values"] = clipped
            record["clipped_source_values"] = int(clipped.sum())
        else:
            record["source_offsets"] = array_identity(encoding.offsets)
            saved[f"{mode}_g{g}_offsets"] = encoding.offsets
            record["clipped_source_values"] = 0
        source64 = source.astype(np.float64)
        error = np.sum((encoding.reconstructed() - source64) ** 2, axis=-1)
        saved[f"{mode}_g{g}_ideal_affine_coefficient_error_squared"] = error
        record["ideal_affine_coefficient_error_squared"] = float(error.sum())
        record["source_row_count"] = encoding.steps.size
        record["constant_source_rows"] = int(np.sum(source.min(-1) == source.max(-1)))
        # Prepared W8 scaling follows the declared source retirement, then
        # K groups accumulate in their original order.
        part = part * weight_step[:, None, :]
        accumulated = part if accumulated is None else accumulated + part
        groups.append(record)
    output = restore_products(torch.from_numpy(accumulated), 2).numpy()
    if bias is not None:
        output += bias[None, :, None, None]
    assert np.isfinite(output).all()
    return output, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adaptive", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    adaptive = json.loads(args.adaptive.read_text())
    audit = json.loads(args.audit.read_text())
    assert adaptive["status"] == audit["status"] == "complete"
    assert audit["adaptive_report_sha256"] == digest(args.adaptive)
    parent_path = ROOT / adaptive["source_report"]
    assert digest(parent_path) == adaptive["source_report_sha256"]
    parent = json.loads(parent_path.read_text())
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
        adaptive_report=str(args.adaptive.resolve().relative_to(ROOT)),
        adaptive_report_sha256=digest(args.adaptive),
        audit_report=str(args.audit.resolve().relative_to(ROOT)),
        audit_report_sha256=digest(args.audit),
        operators=[],
        limitations=[
            "Established affine baselines, not a new quantization algorithm; current ranges, no per-layer activation calibration.",
            "Same48 frozen sources/W8/fixed inverse, not new inputs, changed-network inference or target cycles/energy.",
            "Free offsets reuse the old packed producer encoder with arbitrary FP32 offsets; zero-point8 includes zero and uses an integer offset before scaling. Different numerical contracts.",
            "Free-offset source retirement is FP32(dot)*step + FP32(Wsum)*offset; zero-point retirement merges exact integer dot+center*Wsum before FP32 scaling. W8 scale and ordered K accumulation follow.",
            "Coefficient SSE describes exact affine reconstruction in binary64, not an elementwise FP32 dequantization graph.",
            "I16 prepared sums cost padded256B/N128 bank; both uncached reads and once-per-context reads are recorded. Retaining expanded FP32 sums would need another512B per live context.",
            "Packed logical headers do not establish aligned physical transfers. Observers, encoders, correction ALUs, zero-point multiplication and queues remain additional.",
        ],
    )
    for i, (identity, data, weight, bias) in enumerate(operators(ROOT, work_path)):
        old = adaptive["operators"][i]
        gate = audit["operators"][i]
        assert (
            identity["capture"],
            identity["layer"],
            identity["source_arrays_sha256"],
        ) == (old["capture"], old["layer"], old["source_arrays_sha256"])
        assert (gate["capture"], gate["layer"]) == (
            identity["capture"],
            identity["layer"],
        ) and gate["passed"]
        historic = next(
            c
            for c in parent["operators"][i]["cases"]
            if c["key"] == "exact-producer-trim"
        )
        weights = encoded_weights(weight, historic["groups"])
        coefficient = subtile_inputs(torch.from_numpy(data["patches"]), 2).numpy()
        pairs = []
        saved = {}
        for g, first in enumerate(range(0, coefficient.shape[-1], 256)):
            value = coefficient[:, :, first : first + 256]
            pair = tuple(encode(value, b) for b in (8, 9))
            pairs.append(pair)
            saved[f"g{g}_source_minimum"] = value.min(-1)
            saved[f"g{g}_source_maximum"] = value.max(-1)
            saved[f"g{g}_source_squared_energy"] = np.sum(
                value.astype(np.float64) ** 2, axis=-1
            )
        cases = []
        for policy in (("fixed8", 8, 0), ("fixed9", 9, 0), ("adaptive9-s8", 0, 8)):
            values, groups = execute_policy(pairs, weights, bias, policy, {})
            metrics, region = error_record(values, data["reference_fp64"])
            golden = next(c for c in old["cases"] if c["name"] == policy[0])
            assert groups == golden["groups"] and metrics == golden["metrics"]
            assert array_identity(values) == golden["output_identity"]
            saved[policy[0] + "_region_error_squared"] = region
            cases.append(
                dict(
                    name=policy[0],
                    metrics=metrics,
                    groups=groups,
                    output_identity=array_identity(values),
                    historical_match=True,
                )
            )
        for mode in MODES:
            values, groups = affine_policy(coefficient, weights, bias, mode, saved)
            metrics, region = error_record(values, data["reference_fp64"])
            saved[mode + "_region_error_squared"] = region
            cases.append(
                dict(
                    name=mode,
                    metrics=metrics,
                    groups=groups,
                    output_identity=array_identity(values),
                )
            )
        path = output / f"operator{i:03d}.npz"
        np.savez_compressed(path, **saved)
        report["operators"].append(
            dict(
                **identity,
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
                cases=cases,
            )
        )
        if (i + 1) % 12 == 0:
            save_report(output / "report.json", report)
        print(json.dumps(dict(operator=i, complete=True)), flush=True)
    assert len(report["operators"]) == 48
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - start,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
