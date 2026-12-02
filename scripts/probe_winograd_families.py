#!/usr/bin/env python3
"""Compare published bilinear filters on unchanged common-output patches.

No activation calibration, model download or modified full graph is needed.
Published interpolation families are controls, not a new convolution algorithm.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

from activation_pilot import ROOT, ENGINE, digest, revision, write_json
from rational_winograd import construct, F4_FAMILIES
from symbolic_fourier import sfc4
from symbolic_fourier_46 import sfc4_46
from bilinear_filter_reference import evaluate as evaluate_flat
from report_headroom_temporal import verify_source
from winograd_family_candidate import evaluate
from winograd_streaming import use_product_backend


SOURCES = (
    "probe_winograd_families.py",
    "rational_winograd.py",
    "winograd_family_candidate.py",
    "block_scale_formats.py",
    "winograd_reference.py",
    "winograd_streaming.py",
    "activation_pilot.py",
    "symbolic_fourier.py",
    "symbolic_fourier_46.py",
    "bilinear_filter_forms.py",
    "bilinear_filter_reference.py",
)


def as_array(values):
    return values.detach().cpu().numpy()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--engine-library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--families",
        nargs="+",
        choices=[*F4_FAMILIES, "sfc4", "sfc4-46"],
        default=list(F4_FAMILIES),
        help="Predeclared controls; standard is required for byte comparison",
    )
    args = parser.parse_args()
    if "standard" not in args.families or len(set(args.families)) != len(args.families):
        parser.error("unique families including the standard control required")
    if revision(ROOT)["dirty"] or revision(ENGINE)["dirty"]:
        raise ValueError("committed clean sources required")
    original_path = args.probe / "report.json"
    original = json.loads(original_path.read_text())
    if (
        original["kind"] != "sana-common-output-winograd-selection-probe"
        or original["status"] != "complete"
        or not original["native_matches_capture"]
        or digest(args.engine_library) != original["product_library_sha256"]
        or revision(ENGINE)["commit"] != original["engine"]["commit"]
    ):
        raise ValueError("complete unchanged strict-library probe required")
    verify_source(original, ROOT)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    checkpoint = original["checkpoint"]
    filename = "vae/diffusion_pytorch_model.safetensors"
    path = (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + checkpoint["repository"].replace("/", "--"))
        / "snapshots"
        / checkpoint["revision"]
        / filename
    )
    if digest(path) != checkpoint["files_sha256"][filename]:
        raise ValueError("immutable checkpoint changed")
    families = {}
    for name in args.families:
        if name == "sfc4-46":
            families[name] = sfc4_46()
        elif name == "sfc4":
            families[name] = sfc4()
        else:
            families[name] = construct(4, F4_FAMILIES[name])
    report = {
        "schema": 1,
        "kind": (
            "verified-flat-bilinear-family-probe"
            if "sfc4-46" in families
            else (
                "verified-bilinear-family-probe"
                if "sfc4" in families
                else "verified-winograd-family-probe"
            )
        ),
        "status": "running",
        "experiments": revision(ROOT),
        "engine": revision(ENGINE),
        "checkpoint": checkpoint,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "product_backend": "engine",
        "product_library_sha256": digest(args.engine_library),
        "source_probe_sha256": digest(original_path),
        "source_probe": args.probe.name,
        "source_sha256": {name: digest(ROOT / "scripts" / name) for name in SOURCES},
        "families": {name: scheme.metadata() for name, scheme in families.items()},
        "operators": [],
        "rows": [],
        "limitations": [
            "Existing published bilinear filtering controls, fixed before examining current inputs; not a new algorithm or trained transform",
            "Same frozen regions and checkpoint as the original probe; no changed full-model trajectory or generative task-quality result",
            "Every candidate is an offline numerical control; no free multi-candidate runtime decision is proposed",
            "Naive transform counts exclude CSE, shifts/multiplier implementation, buffers and coefficient traffic; matrix vectors are not chip timing or energy",
        ],
    }
    args.output.mkdir(parents=True, exist_ok=False)
    report_path = args.output / "report.json"
    write_json(report_path, report)
    with safe_open(path, framework="pt", device="cpu") as archive:
        with use_product_backend("engine", args.engine_library):
            for number, operator in enumerate(original["operators"]):
                source_path = args.probe / operator["arrays"]
                if digest(source_path) != operator["arrays_sha256"]:
                    raise ValueError("frozen common-region evidence changed")
                prefix = "decoder." + operator["layer"]
                weight = archive.get_tensor(prefix + ".weight").bfloat16().float()
                if (
                    hashlib.sha256(weight.numpy().tobytes()).hexdigest()
                    != operator["weight_fp32_sha256"]
                ):
                    raise ValueError("BF16-derived operator coefficients changed")
                bias = None
                if operator["bias_fp32_sha256"] is not None:
                    bias = archive.get_tensor(prefix + ".bias").bfloat16().float()
                    if (
                        hashlib.sha256(bias.numpy().tobytes()).hexdigest()
                        != operator["bias_fp32_sha256"]
                    ):
                        raise ValueError("operator bias changed")
                    bias = bias.cuda()
                weight = weight.cuda()
                arrays = {}
                with np.load(source_path, allow_pickle=False) as source:
                    patches = torch.from_numpy(source["patches"]).cuda()
                    reference = source["reference_fp64"]
                    narrow = operator["shape_only_bf16_f4_preferred_to_int8_f2"]
                    baseline_name = "f4-bf16" if narrow else "f2-linear"
                    baseline_error = source[baseline_name + "-error_squared"]
                    baseline_vectors = (
                        operator["f4_bf16_work"]["bf16_partial_vectors"] // len(patches)
                        if narrow
                        else 64
                        * ((weight.shape[1] + 255) // 256)
                        * ((weight.shape[0] + 127) // 128)
                    )
                    for family, rational in families.items():
                        flat = family == "sfc4-46"
                        scheme = (
                            rational
                            if flat
                            else rational.torch(dtype=torch.float32, device="cuda")
                        )
                        for format in ("bf16", "pot", "linear"):
                            candidate = family + "-" + format
                            evaluator = evaluate_flat if flat else evaluate
                            value, work = evaluator(
                                patches, weight, scheme, format=format
                            )
                            if bias is not None:
                                value += bias[None, :, None, None]
                            output = as_array(value)
                            if (
                                family == "standard"
                                and output.tobytes()
                                != source[f"f4-{format}-output"].tobytes()
                            ):
                                raise ValueError(
                                    "standard control changed its output bytes"
                                )
                            error = np.square(
                                output.astype(np.float64) - reference
                            ).sum((1, 2, 3))
                            arrays[candidate + "-output"] = output
                            arrays[candidate + "-error_squared"] = error
                            vectors = work["input_vectors"] // len(patches)
                            take = (error <= baseline_error) & (
                                vectors < baseline_vectors
                            )
                            report["rows"].append(
                                {
                                    "operator": number,
                                    "layer": operator["layer"],
                                    "family": family,
                                    "format": format,
                                    "sample_regions": len(patches),
                                    "baseline": baseline_name,
                                    "baseline_sample_sse": float(baseline_error.sum()),
                                    "candidate_sample_sse": float(error.sum()),
                                    "baseline_vectors_per_region": baseline_vectors,
                                    "candidate_vectors_per_region": vectors,
                                    "same_sse_oracle_regions": int(take.sum()),
                                    "same_sse_oracle_saved_vectors": int(take.sum())
                                    * max(baseline_vectors - vectors, 0),
                                    **work,
                                }
                            )
                destination = args.output / f"operator{number:03d}.npz"
                np.savez_compressed(destination, **arrays)
                report["operators"].append(
                    {
                        **operator,
                        "source_arrays_sha256": operator["arrays_sha256"],
                        "arrays": destination.name,
                        "arrays_sha256": digest(destination),
                    }
                )
                write_json(report_path, report)
                print(
                    number,
                    operator["layer"],
                    f"{len(families)} verified families complete",
                    flush=True,
                )
    report["standard_outputs_byte_exact"] = True
    report["status"] = "complete"
    write_json(report_path, report)


if __name__ == "__main__":
    main()
