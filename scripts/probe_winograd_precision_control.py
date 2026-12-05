"""Execute matched post-transform F2 precision controls on full frozen outputs."""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import digest
from block_scale_formats import multiply, prepare
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from probe_spatial_digit_quality import error_record
from winograd_precision_control import coefficients, evaluate
from winograd_error_observer import restore_products
import torch


ROOT = Path(__file__).resolve().parents[1]
PAIRS = ((8, 8), (9, 8), (10, 8), (8, 9), (9, 9))


def summarize(rows):
    result = []
    for capture in sorted({o["capture"] for o in rows}):
        selected = [o for o in rows if o["capture"] == capture]
        for activation, weight in PAIRS:
            cases = [
                next(
                    c
                    for c in o["cases"]
                    if (c["activation_bits"], c["weight_bits"]) == (activation, weight)
                )
                for o in selected
            ]
            error = sum(c["metrics"]["sum_squared_error"] for c in cases)
            energy = sum(c["metrics"]["reference_squared_energy"] for c in cases)
            result.append(
                dict(
                    capture=capture,
                    activation_bits=activation,
                    weight_bits=weight,
                    operators=len(cases),
                    sum_squared_error=error,
                    reference_squared_energy=energy,
                    relative_l2=float(np.sqrt(error / energy)) if energy else None,
                    issued_vectors=sum(
                        g["issued_vectors"] for c in cases for g in c["groups"]
                    ),
                    dense_one_digit_vectors=sum(
                        g["dense_one_digit_vectors"] for c in cases for g in c["groups"]
                    ),
                    prepared_digit_bank_bytes=sum(
                        g["prepared_digit_bank_bytes"]
                        for c in cases
                        for g in c["groups"]
                    ),
                    wins_vs_regional_linear8=sum(
                        c["metrics"]["sum_squared_error"]
                        < o["regional_linear8_metrics"]["sum_squared_error"]
                        for c, o in zip(cases, selected)
                    ),
                )
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--regional", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "winograd_precision_control.py",
            "frozen_spatial_inputs.py",
            "spatial_digit_execution.py",
            "spatial_affine_winograd.py",
            "winograd_reference.py",
            "winograd_error_observer.py",
            "probe_spatial_digit_quality.py",
            "block_scale_formats.py",
            "winograd_streaming.py",
            "zero_product_rows.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    regional = json.loads(args.regional.read_text())
    assert regional["status"] == "complete"
    assert regional["source_report_sha256"] == digest(args.source)
    assert regional["quantization_contract"]["source_encoding"] == "linear"
    assert regional["quantization_contract"]["weight_encoding"] == "linear"
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        scope=__doc__,
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        regional_report=str(args.regional.resolve().relative_to(ROOT)),
        regional_report_sha256=digest(args.regional),
        precision_pairs=PAIRS,
        operators=[],
        arithmetic="FP32 historical B/G transforms; current per-coordinate K256 containing linear scales; INT8 digits and INT32 group reconstruction; FP32 source step then weight step, ascending group accumulation, historical FP32 inverse, bias last",
        limitations=[
            "Frozen reused operator samples, not changed-network feedback or generative quality",
            "Zero-aware digit work includes all extra products; matrix vectors and aggregate bank payloads are not target cycles or energy",
            "FP64 wide products are offline verification only, never runtime policy work",
            "Source transforms, quantization, statistics, digit preparation, inverse, compaction, ports and programming require a separate cost model",
            "Historical outputs used GPU FP32 transforms/retirement; the new CPU graph is compared separately rather than assumed bit-identical",
        ],
    )
    save_report(args.output / "report.json", report)
    for index, (identity, data, weight, bias) in enumerate(
        operators(ROOT, args.source)
    ):
        previous = next(
            o
            for o in regional["operators"]
            if o["capture"] == identity["capture"] and o["layer"] == identity["layer"]
        )
        for name in ("source_arrays_sha256", "weight_fp32_sha256", "bias_fp32_sha256"):
            assert identity[name] == previous[name]
        source, kernel = coefficients(data["patches"], weight)
        legacy_products, _ = multiply(
            torch.from_numpy(source),
            prepare(torch.from_numpy(kernel), "linear"),
            "linear",
        )
        legacy_cpu = restore_products(legacy_products, 2).numpy()
        if bias is not None:
            legacy_cpu += bias[None, :, None, None]
        historical_difference = None
        saved = dict(
            reference_region_squared_energy=np.square(data["reference_fp64"]).sum(
                (1, 2, 3)
            )
        )
        cases = []
        for activation, weight_bits in PAIRS:
            key = f"a{activation}w{weight_bits}"
            arrays, groups = evaluate(
                source,
                kernel,
                bias,
                activation_bits=activation,
                weight_bits=weight_bits,
            )
            if activation == weight_bits == 8:
                np.testing.assert_array_equal(arrays["output"], legacy_cpu)
                difference = arrays["output"].astype(np.float64) - data[
                    "f2-linear-output"
                ].astype(np.float64)
                historical_difference = dict(
                    different_values=int(np.count_nonzero(difference)),
                    maximum_absolute_difference=float(
                        np.abs(difference).max(initial=0)
                    ),
                    sum_squared_difference=float(np.square(difference).sum()),
                    current_cpu_control_byte_identical=True,
                )
            metric, error = error_record(arrays["output"], data["reference_fp64"])
            saved.update({key + "_" + name: value for name, value in arrays.items()})
            saved[key + "_region_squared_error"] = error
            cases.append(
                dict(
                    key=key,
                    activation_bits=activation,
                    weight_bits=weight_bits,
                    metrics=metric,
                    groups=groups,
                )
            )
        target = args.output / f"operator{index:03d}.npz"
        np.savez_compressed(target, **saved)
        report["operators"].append(
            dict(
                **identity,
                source_shape=list(data["patches"].shape),
                output_shape=list(data["reference_fp64"].shape),
                regional_linear8_metrics=next(
                    m for m in previous["metrics"] if m["case"] == "group_retired_fp32"
                ),
                regional_issued_vectors=sum(
                    g["issued_vectors"]
                    for g in previous["execution"]
                    if g["source_mode"] == "none"
                ),
                historical_gpu_linear8_difference=historical_difference,
                cases=cases,
                arrays=str(target.relative_to(ROOT)),
                arrays_sha256=digest(target),
            )
        )
        save_report(args.output / "report.json", report)
        print(
            f"operator {index}: {identity['layer']}, all five precisions complete",
            flush=True,
        )
    report.update(
        status="complete",
        inputs=summarize(report["operators"]),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(args.output / "report.json", report)
    print(json.dumps(report["inputs"], indent=2), flush=True)


if __name__ == "__main__":
    main()
