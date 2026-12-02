#!/usr/bin/env python3
"""Run fixed encoded3D convolution controls on audited native LTX regions.

This is sampled local numerical evaluation. It does not execute a modified full
model, choose a live policy, or estimate target-chip latency/energy.
"""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
import torch.nn.functional as functional

from array_evidence_audit import array_identity, digest
from campaign_source_audit import verify_source
from convolution3d_runtime import SCHEMES, encode_source, inverse, multiply, prepare
from ltx_capture_data import call, load
from winograd_streaming import use_product_backend


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "ltx_convolution_controls.py",
    "convolution3d_runtime.py",
    "block_scale_formats.py",
    "encoded_block_products.py",
    "winograd_streaming.py",
    "winograd_reference.py",
    "zero_product_rows.py",
    "symbolic_fourier.py",
    "symbolic_fourier_46.py",
    "tensor_filter_forms.py",
    "bilinear_filter_forms.py",
    "rational_winograd.py",
    "ltx_capture_data.py",
    "array_evidence_audit.py",
    "campaign_source_audit.py",
)


def as_array(value):
    return value.detach().cpu().numpy()


def save(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def checked_capture(args):
    capture = load(args.capture, parent=args.parent)
    audit = json.loads(args.capture_audit.read_text())
    verify_source(audit, ROOT)
    if (
        audit["capture_report_sha256"] != digest(args.capture / "report.json")
        or audit["parent_report_sha256"]
        != (digest(args.parent / "report.json") if args.parent else None)
        or len(audit["calls"]) != len(capture.report["calls"])
        or not capture.report.get("capture_matches_native_bytes")
    ):
        raise ValueError(
            "a matching complete independent byte-checked native capture audit is required"
        )
    if args.limit is not None and not 1 <= args.limit <= len(capture.report["calls"]):
        raise ValueError(
            "limit must select a nonempty prefix of the native call inventory"
        )
    if len(set(args.schemes)) != len(args.schemes):
        raise ValueError("duplicate convolution methods are not independent cases")
    if args.backend == "engine" and args.device != "cuda":
        raise ValueError("engine product backend requires CUDA")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if args.backend == "engine":
        if not args.library.is_file():
            raise ValueError("engine library must be a local built file")
        if (
            args.expected_library_sha
            and digest(args.library) != args.expected_library_sha
        ):
            raise ValueError("engine library differs from requested binary identity")
    elif args.expected_library_sha:
        raise ValueError("a library identity requires the engine backend")
    return capture


def metrics(value, reference):
    error = (value.double() - reference).square().sum((1, 2, 3, 4))
    norm = reference.square().sum((1, 2, 3, 4))
    if (norm <= 0).any() or not torch.isfinite(error).all():
        raise ValueError(
            "positive finite region reference energy required for relative metrics"
        )
    return dict(
        pooled_sse=float(error.sum()),
        relative_rms=float((error.sum() / norm.sum()).sqrt()),
        maximum_region_relative_rms=float((error / norm).sqrt().max()),
    ), as_array(error)


@torch.inference_mode()
def run(args):
    capture = checked_capture(args)
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("committed clean numerical sources required")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        schema=1,
        kind="ltx-encoded-convolution-controls",
        status="running",
        experiments=dict(
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            dirty=False,
        ),
        source_sha256={name: digest(ROOT / "scripts" / name) for name in SOURCES},
        software={name: version(name) for name in ("torch", "numpy")},
        capture_report_sha256=digest(args.capture / "report.json"),
        capture_audit_sha256=digest(args.capture_audit),
        parent_report_sha256=(
            digest(args.parent / "report.json") if args.parent else None
        ),
        checkpoint=capture.report["checkpoint"],
        library_sha256=digest(args.library) if args.backend == "engine" else None,
        settings=dict(
            device=args.device,
            backend=args.backend,
            schemes=args.schemes,
            limit=args.limit,
            expected_library_sha=args.expected_library_sha,
            save_operands=args.save_operands,
            inverse_graphs=["default", "temporal-factorized"],
            source_format="linear",
            K=256,
            N=128,
            reference="FP64 valid convolution on captured native operand views",
        ),
        operators=[],
        limitations=[
            "Fixed local sampled controls, not modified full-model or generative-task evaluation.",
            "Each method has its own valid transform/reduction grouping; this changes quantization error.",
            "INT8 K256/N128 is a proposed mode; integer-valued BF16 engine products are numerical oracles.",
            "Transform/quantizer calls materialize tensors; no physical SRAM schedule or free linear work is inferred.",
            "Conditional zero windows, array payloads and prepared weights do not measure actual transfers or energy.",
            "Compact mode omits fixed encoded weights, binding their exact regenerated values by array identity.",
            "Independent integer-dot replay requires full operands or fingerprint-checked weight regeneration.",
        ],
    )
    report_path = args.output / "report.json"
    save(report_path, report)
    limit = args.limit or len(capture.report["calls"])
    with use_product_backend(
        args.backend, args.library if args.backend == "engine" else None
    ):
        for number in range(limit):
            row, data = call(capture, number)
            if not data:
                report["operators"].append(
                    dict(
                        operator=number,
                        layer=row["layer"],
                        excluded=True,
                        reason="no sampled complete region",
                    )
                )
                save(report_path, report)
                continue
            patches, weight, bias = (
                torch.from_numpy(data[key]).to(args.device)
                for key in ("patches", "weight", "bias")
            )
            reference = functional.conv3d(
                patches.double(), weight.double(), bias.double()
            )
            native = torch.from_numpy(data["native_regions"]).to(args.device)
            native_metrics, _ = metrics(native, reference)
            outputs = dict(
                reference_fp64=as_array(reference),
                native_regions=data["native_regions"],
            )
            cases = []
            for name in args.schemes:
                plan = prepare(weight, name)
                state = encode_source(patches, plan)
                products, work = multiply(state, plan)
                encoded_weights = {
                    "weight_codes": as_array(plan.weights.codes),
                    "weight_scales": as_array(plan.weights.scales),
                }
                identities = {
                    key: array_identity(value) for key, value in encoded_weights.items()
                }
                arrays = dict(
                    codes=as_array(state.codes),
                    scales=as_array(state.scales),
                    lhs_nonzero=as_array(state.lhs_nonzero),
                    rhs_nonzero=as_array(plan.rhs_nonzero),
                    plane_products=as_array(products),
                )
                if args.save_operands:
                    arrays.update(encoded_weights)
                if isinstance(plan.output_transform, torch.Tensor):
                    arrays["output_transform"] = as_array(plan.output_transform)
                elif plan.output_transform is not None:
                    arrays["inverse_axis"] = as_array(plan.output_transform.output)
                if plan.factored_inverse is not None:
                    arrays["spatial_output"] = as_array(plan.factored_inverse[0])
                    arrays["temporal_output"] = as_array(plan.factored_inverse[1])
                filename = f"operator{number:03d}-{name}-operands.npz"
                np.savez_compressed(args.output / filename, **arrays)
                operands = dict(
                    arrays=filename,
                    arrays_sha256=digest(args.output / filename),
                    encoded_weight_identities=identities,
                    contains_encoded_weights=args.save_operands,
                )
                graphs = (
                    ("default", "temporal-factorized")
                    if plan.factored_inverse is not None
                    else ("default",)
                )
                for graph in graphs:
                    value = (
                        inverse(products, plan, len(patches), graph=graph)
                        + bias[None, :, None, None, None]
                    )
                    result, error = metrics(value, reference)
                    label = name if graph == "default" else name + "-factorized-inverse"
                    outputs[label + "__output"] = as_array(value)
                    outputs[label + "__error_sse"] = error
                    entry = dict(
                        scheme=label, inverse_graph=graph, **work, **result, **operands
                    )
                    if graph != "default":
                        entry["receiving_reused_from"] = name
                    cases.append(entry)
                    print(number, label, "relative", result["relative_rms"], flush=True)
                del encoded_weights, arrays
            filename = f"operator{number:03d}-outputs.npz"
            np.savez_compressed(args.output / filename, **outputs)
            report["operators"].append(
                dict(
                    operator=number,
                    layer=row["layer"],
                    excluded=False,
                    channels=row["input_shape"][1],
                    outputs=row["output_shape"][1],
                    samples=row["samples"],
                    native_dtype=row["output_dtype"],
                    native_vs_fp64=native_metrics,
                    native_arrays_sha256=row["arrays_sha256"],
                    arrays=filename,
                    arrays_sha256=digest(args.output / filename),
                    schemes=cases,
                )
            )
            save(report_path, report)
    report["status"] = "complete"
    save(report_path, report)
    print("COMPLETE", len(report["operators"]), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--capture-audit", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--backend", choices=("engine", "torch"), default="engine")
    parser.add_argument(
        "--library",
        type=Path,
        default=ROOT
        / "deps/tensor-inference-engine/build-packed-checked/libtensor_inference_engine_torch.so",
    )
    parser.add_argument("--expected-library-sha")
    parser.add_argument("--schemes", nargs="+", choices=SCHEMES, default=list(SCHEMES))
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--save-operands",
        action="store_true",
        help="also preserve fixed encoded weights for standalone integer-dot replay",
    )
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
