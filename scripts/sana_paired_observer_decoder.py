#!/usr/bin/env python3
"""Complete SANA decoder controls with current-region bilinear routing."""

import argparse
from contextlib import nullcontext
from functools import partial
import json
from pathlib import Path

from huggingface_hub import snapshot_download
import numpy as np
import torch

from activation_pilot import ROOT, ENGINE, digest, revision, write_json
from decoder_trial import run
from modern_models import SANA
from paired_filter_context import routed
from reference_policy import ReferencePolicy
from paired_integer_observer import FORMATS as INTEGER_FORMATS
from sana_bilinear_decoder import SOURCES as BASELINE_SOURCES
from sana_decoder_feedback import metrics
from shared_decoder_comparison import compare as compare_shared, measure_streamed
from winograd_decoder_pilot import eligible
from winograd_streaming import use_product_backend


SOURCES = tuple(
    sorted(
        set(
            BASELINE_SOURCES
            + (
                "sana_paired_observer_decoder.py",
                "paired_filter_context.py",
                "paired_bilinear_convolution.py",
                "paired_bilinear_runtime.py",
                "encoded_block_products.py",
                "paired_error_model.py",
                "paired_error_metadata.py",
                "paired_integer_observer.py",
                "coefficient_codecs.py",
                "encoded_weight_bank.py",
                "shared_encoded_products.py",
                "paired_shared_weights.py",
                "shared_decoder_comparison.py",
                "streamed_bilinear_receiver.py",
                "reference_policy.py",
            )
        )
    )
)
CASES = (
    ("fixed-f2", "f2", None),
    ("fixed-sfc46", "sfc46", None),
    ("auto-r1-dyadic3", "auto", "dyadic3"),
    ("auto-r1-pot", "auto", "pot"),
)


def selected_cases(formats):
    if (
        not formats
        or len(set(formats)) != len(formats)
        or any(
            format not in ("fp32", "pot", "dyadic3", *INTEGER_FORMATS)
            for format in formats
        )
    ):
        raise ValueError("nonempty unique known observer formats required")
    return (*CASES[:2], *(("auto-r1-" + format, "auto", format) for format in formats))


def validate_controls(reference, report):
    if (
        reference["status"] != "complete"
        or reference["settings"]["count"] < report["settings"]["count"]
    ):
        raise ValueError("complete old fixed controls with enough inputs required")
    for key in (
        "checkpoint",
        "engine",
        "product_library_sha256",
        "input_sha256",
        "input_manifest_sha256",
    ):
        if reference[key] != report[key]:
            raise ValueError(f"old fixed control {key} differs")
    labels = {row["case"] for row in reference["cases"]}
    if not {"original", "mixed-linear-f2", "mixed-linear-sfc4-46"} <= labels:
        raise ValueError("old F2 and46 complete controls required")


def compare_fixed(reference, directory, report):
    old = {case["case"]: case for case in reference["cases"]}
    comparisons = []
    count = report["settings"]["count"]
    for case in report["cases"]:
        if case["case"] not in ("fixed-f2", "fixed-sfc46"):
            continue
        baseline = old[
            "mixed-linear-f2" if case["case"] == "fixed-f2" else "mixed-linear-sfc4-46"
        ]
        relative = Path(baseline["arrays"]).relative_to(
            Path("results") / directory.name
        )
        if (
            ".." in relative.parts
            or digest(directory / relative) != baseline["arrays_sha256"]
        ):
            raise ValueError("old fixed output container changed")
        with np.load(directory / relative, allow_pickle=False) as expected, np.load(
            Path(case["arrays"]), allow_pickle=False
        ) as actual:
            comparisons.append(
                {
                    "case": case["case"],
                    "raw_byte_identical": actual["raw"].tobytes()
                    == expected["raw"][:count].tobytes(),
                    "image_byte_identical": actual["images"].tobytes()
                    == expected["images"][:count].tobytes(),
                    "raw_vs_old_control": metrics(
                        actual["raw"], expected["raw"][:count]
                    ),
                }
            )
    return comparisons


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--tile-batch", type=int, default=64)
    parser.add_argument("--engine-library", type=Path, required=True)
    parser.add_argument("--fixed-controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--observer-formats", nargs="+", default=["dyadic3", "pot"])
    parser.add_argument(
        "--shared-weight-control",
        action="store_true",
        help="also run each auto case with verified shared RHS codes and row fusion",
    )
    parser.add_argument(
        "--stream-shared-inverse-control",
        action="store_true",
        help="also measure the changed summation graph of a one-plane/N128 inverse",
    )
    parser.add_argument(
        "--frozen-reference-control",
        action="store_true",
        help="offline diagnostic: keep materialized choices with live streamed computations",
    )
    args = parser.parse_args()
    if min(args.count, args.tile_batch) < 1:
        parser.error("positive count and tile batch required")
    if args.stream_shared_inverse_control and not args.shared_weight_control:
        parser.error("streamed inverse control requires --shared-weight-control")
    if args.frozen_reference_control and not args.stream_shared_inverse_control:
        parser.error(
            "frozen reference control requires --stream-shared-inverse-control"
        )
    cases = [(*case, False, False) for case in selected_cases(args.observer_formats)]
    if args.shared_weight_control:
        cases.extend(
            ("auto-r1-" + format + "-shared-bank", "auto", format, True, False)
            for format in args.observer_formats
        )
    if args.stream_shared_inverse_control:
        cases.extend(
            (
                "auto-r1-" + format + "-shared-bank-streamed-inverse",
                "auto",
                format,
                True,
                True,
            )
            for format in args.observer_formats
        )
    if revision(ROOT)["dirty"] or revision(ENGINE)["dirty"]:
        raise ValueError("committed clean sources required")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    input_path, manifest_path = args.inputs / "inputs.npz", args.inputs / "inputs.json"
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest["status"] != "complete"
        or digest(input_path) != manifest["arrays_sha256"]
    ):
        raise ValueError("complete unchanged native inputs required")
    with np.load(input_path, allow_pickle=False) as archive:
        inputs, reference = (
            archive["inputs"][: args.count].copy(),
            archive["raw"][: args.count].copy(),
        )
    if len(inputs) != args.count:
        raise ValueError("requested native inputs unavailable")
    directory = Path(
        snapshot_download(
            SANA[0],
            revision=SANA[1],
            allow_patterns=["vae/*"],
            local_files_only=True,
        )
    )
    checkpoint = {
        "repository": SANA[0],
        "revision": SANA[1],
        "files_sha256": {
            str(path.relative_to(directory)): digest(path)
            for path in sorted((directory / "vae").glob("*"))
            if path.is_file()
        },
    }
    if any(
        checkpoint[key] != manifest["checkpoint"][key]
        for key in ("repository", "revision")
    ) or any(
        manifest["checkpoint"]["files_sha256"].get(name) != sha
        for name, sha in checkpoint["files_sha256"].items()
    ):
        raise ValueError("native checkpoint identity changed")
    report = {
        "schema": 1,
        "kind": "sana-paired-observer-decoder",
        "model": "dc-ae-sana-decoder",
        "experiments": revision(ROOT),
        "engine": revision(ENGINE),
        "checkpoint": checkpoint,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "product_backend": "engine",
        "product_library_sha256": digest(args.engine_library),
        "input_sha256": digest(input_path),
        "input_manifest_sha256": digest(manifest_path),
        "inputs": manifest,
        "source_sha256": {name: digest(ROOT / "scripts" / name) for name in SOURCES},
        "fixed_control_report_sha256": digest(args.fixed_controls / "report.json"),
        "settings": {
            "count": args.count,
            "tile_batch": args.tile_batch,
            "narrow_tile_batch": 64,
            "minimum_outputs": 128,
            "rank": 1,
            "margin": 1,
            "formats": args.observer_formats,
            "zero_aware": True,
            "shared_weight_control": args.shared_weight_control,
            "stream_shared_inverse_control": args.stream_shared_inverse_control,
            "frozen_reference_control": args.frozen_reference_control,
            "TF32": False,
        },
        "limitations": [
            "Known filters and a low-rank/block-diagonal surrogate; no strict local-error guarantee",
            "Live source encodings and both observers are charged; only selected receiving products execute",
            "Weight-only FP64 preparation and the source-scale numerical oracle are not finite hardware implementations",
            "POT/dyadic metadata decodes to FP32; integer metadata executes in INT64 with FP32 group postscaling; observer descriptors are not shared",
            "Optional shared-bank cases verify code aliases but retain original scales/factors; gather/copy counters are explicit",
            "Conditional shared RHS programming assumes cold residency per current tile batch; it is not measured chip traffic or energy",
            "Optional spatial inverse changes FP32 summation; downstream inputs/policies can change and are measured separately",
            "Optional frozen reference choices are an offline evaluation intervention, not an online hardware policy or calibration proposal",
            "E7 reuses quantizer normalization but its subtraction/rounding/conversion and storage remain charged",
            "Logical materialization counters do not prove2MiB buffer fit or a bank schedule",
            "CUDA execution is not target timing/energy; reused native inputs are not pristine holdout task quality",
            "Different batch shapes can change inverse-transform FP32 rounding; old fixed controls are compared explicitly",
        ],
    }
    fixed = json.loads((args.fixed_controls / "report.json").read_text())
    validate_controls(fixed, report)
    from diffusers import AutoencoderDC

    model = AutoencoderDC.from_pretrained(
        directory, subfolder="vae", torch_dtype=torch.bfloat16
    )
    model.eval().requires_grad_(False).to("cuda")
    layers = {
        name: layer
        for name, layer in eligible(model.decoder).items()
        if layer.out_channels >= 128
    }
    if not layers:
        raise ValueError("no eligible decoder convolutions")
    contexts = {"original": lambda row: nullcontext()}
    for label, mode, format, shared, stream in cases:
        contexts[label] = partial(
            routed,
            layers,
            mode=mode,
            format=format,
            margin=1,
            tile_batch=args.tile_batch,
            output=args.output,
            zero_aware=True,
            shared_weights=shared,
            stream_inverse=stream,
        )

    if args.frozen_reference_control:
        for format in args.observer_formats:
            label = (
                "auto-r1-" + format + "-shared-bank-streamed-inverse-frozen-reference"
            )

            def frozen_context(row, format=format):
                baseline = next(
                    case
                    for case in report["cases"]
                    if case["case"] == "auto-r1-" + format + "-shared-bank"
                )
                return routed(
                    layers,
                    row,
                    mode="auto",
                    format=format,
                    margin=1,
                    tile_batch=args.tile_batch,
                    output=args.output,
                    zero_aware=True,
                    shared_weights=True,
                    stream_inverse=True,
                    reference_policy=ReferencePolicy(baseline, args.output),
                )

            contexts[label] = frozen_context

    def decode(values):
        return (
            model.decode(
                torch.from_numpy(values).to("cuda", torch.bfloat16), return_dict=False
            )[0]
            .float()
            .cpu()
            .numpy()
        )

    with use_product_backend("engine", args.engine_library):
        run(args.output, report, inputs, reference, decode, contexts)
    report["status"] = "validating"
    write_json(args.output / "report.json", report)
    try:
        report["fixed_control_comparisons"] = compare_fixed(
            fixed, args.fixed_controls, report
        )
        if args.shared_weight_control:
            report["shared_bank_comparisons"] = compare_shared(report, args.output)
        if args.stream_shared_inverse_control:
            report["streamed_inverse_comparisons"] = measure_streamed(
                report, args.output
            )
    except Exception:
        report["status"] = "invalid"
        write_json(args.output / "report.json", report)
        raise
    report["status"] = "complete"
    write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
