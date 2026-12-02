#!/usr/bin/env python3
"""Compare complete LTX decoder outputs under fixed encoded convolution paths.

Uses local pinned weights and a byte-checked native capture. The native latent
is replayed unchanged; no model download, encoder rerun or text/video generation
is performed. Pixel fidelity is not generative-task quality or target energy.
"""

import argparse
import gc
from importlib.metadata import version
import inspect
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch

from array_evidence_audit import digest, image_conversion, scalar_metrics
from campaign_source_audit import verify_source
from convolution_regions import same_bits
from encoded_convolution_context import eligible, modified
from ltx_capture_data import baseline, load
from ltx_decoder_capture import PINNED_FILES, REVISION
from winograd_streaming import use_product_backend


ROOT = Path(__file__).resolve().parents[1]
CASES = ("original", "spatial-sfc46", "c256-hybrid")
SOURCES = (
    "ltx_encoded_decoder.py",
    "encoded_convolution_context.py",
    "encoded_convolution3d.py",
    "convolution3d_mapper.py",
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
    "ltx_decoder_capture.py",
    "convolution_regions.py",
    "video_input.py",
    "array_evidence_audit.py",
    "campaign_source_audit.py",
)


def save(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def images(raw):
    frames = raw.transpose(0, 2, 1, 3, 4).reshape(-1, raw.shape[1], *raw.shape[-2:])
    return image_conversion(frames)


def inventory(calls, expected):
    expected = [row for row in expected if row["eligible"]]
    if len(calls) != len(expected):
        raise ValueError(
            "executed convolution inventory differs from the native capture"
        )
    for row, original in zip(calls, expected):
        if any(
            row[key] != original[key]
            for key in ("layer", "input_shape", "output_shape")
        ):
            raise ValueError(
                "executed convolution identity or shape differs from native capture"
            )


def inputs(args):
    capture = load(args.capture, parent=args.parent)
    verify_source(capture.report, ROOT)
    audit = json.loads(args.capture_audit.read_text())
    verify_source(audit, ROOT)
    if (
        not capture.report.get("capture_matches_native_bytes")
        or capture.report["checkpoint"]["revision"] != REVISION
        or audit["capture_report_sha256"] != digest(args.capture / "report.json")
        or audit["parent_report_sha256"]
        != (digest(args.parent / "report.json") if args.parent else None)
        or len(audit["calls"]) != len(capture.report["calls"])
        or not args.cases
        or args.cases[0] != "original"
        or len(set(args.cases)) != len(args.cases)
        or args.tile_batch < 1
    ):
        raise ValueError(
            "matching byte-checked native input and unique original-first cases required"
        )
    for name, sha in PINNED_FILES.items():
        if digest(args.checkpoint / name) != sha:
            raise ValueError("local checkpoint differs from the pinned native model")
    if not torch.cuda.is_available() or not args.library.is_file():
        raise ValueError("CUDA and a local strict engine library are required")
    if args.expected_library_sha and digest(args.library) != args.expected_library_sha:
        raise ValueError("engine library differs from the requested binary identity")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("clean committed numerical sources required")
    return capture, baseline(capture)


def finish_case(args, row, actual, expected, reference_images):
    raw = actual.float().cpu().numpy()
    if raw.shape != expected.shape or not np.isfinite(raw).all():
        raise ValueError("finite full-decoder output matching native geometry required")
    converted = images(raw)
    filename = row["case"] + ".npz"
    np.savez_compressed(args.output / filename, raw=raw, images=converted)
    row.update(
        arrays=filename,
        arrays_sha256=digest(args.output / filename),
        raw_vs_original=scalar_metrics(raw, expected),
        image_vs_original=scalar_metrics(converted, reference_images),
        matches_reference_bytes=raw.dtype == expected.dtype
        and raw.tobytes() == expected.tobytes(),
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
    )


@torch.inference_mode()
def run(args):
    capture, data = inputs(args)
    from diffusers import AutoencoderKLLTXVideo

    installed = Path(inspect.getfile(AutoencoderKLLTXVideo))
    if digest(installed) != capture.report["installed_source_sha256"]:
        raise ValueError("installed LTX implementation differs from the native capture")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(installed, args.output / "installed_autoencoder_kl_ltx.py")
    report = dict(
        schema=1,
        kind="ltx-encoded-full-decoder",
        status="running",
        experiments=dict(
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            dirty=False,
        ),
        source_sha256={name: digest(ROOT / "scripts" / name) for name in SOURCES},
        software={
            name: version(name)
            for name in ("torch", "numpy", "diffusers", "transformers")
        },
        checkpoint=capture.report["checkpoint"],
        installed_source_sha256=digest(installed),
        capture_report_sha256=digest(args.capture / "report.json"),
        capture_audit_sha256=digest(args.capture_audit),
        parent_report_sha256=(
            digest(args.parent / "report.json") if args.parent else None
        ),
        baseline_arrays_sha256=capture.report["baseline"]["arrays_sha256"],
        library_sha256=digest(args.library),
        engine=dict(
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=ROOT / "deps/tensor-inference-engine",
                text=True,
            ).strip(),
            dirty=bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"],
                    cwd=ROOT / "deps/tensor-inference-engine",
                )
            ),
        ),
        settings=dict(
            tile_batch=args.tile_batch,
            cases=args.cases,
            latent_shape=list(data["latent"].shape),
            output_shape=list(data["native_output"].shape),
            timestep=0,
            tf32=False,
            bf16_reduced_precision_reduction=False,
            policy="Fixed spatialSFC46 or tensor-hybrid only for C256; odd temporal tails use spatialSFC46",
            source_format="linear-int8",
            K=256,
            N=128,
        ),
        cases=[],
        limitations=[
            "Replay of one native encoded media-test clip, not text/video generation or representative task-quality evaluation",
            "Fixed shape-only paths, not a learned/calibrated or live quality/energy controller",
            "Current-activation INT8 ranges are recomputed; fixed transformed weights are prepared once per layer/context",
            "Spatial tails are padded and charged; odd temporal tails use a real single-frame spatial path",
            "Patch batches and all-plane products are materialized; reported CUDA allocation is not target SRAM liveness",
            "Conditional zero windows are counted but gating is not enabled by this executor",
            "Prepared primary and tail weight representations are both charged, without an implemented shared weight bank",
            "Arithmetic work and payload counts are not target latency, physical traffic or energy",
        ],
    )
    path = args.output / "report.json"
    save(path, report)
    try:
        model = (
            AutoencoderKLLTXVideo.from_pretrained(
                args.checkpoint,
                subfolder="vae",
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )
            .eval()
            .requires_grad_(False)
            .cuda()
        )
        latent = torch.from_numpy(data["latent"]).to("cuda", torch.bfloat16)
        temb = torch.zeros(1, device="cuda", dtype=torch.bfloat16)
        expected = data["native_output"]
        reference_images = images(expected)
        layers = eligible(model.decoder)
        for label in args.cases:
            row = dict(case=label, status="running", calls=[])
            report["cases"].append(row)
            save(path, report)
            torch.cuda.reset_peak_memory_stats()
            if label == "original":

                def hook(name):
                    def record(layer, arguments, result):
                        row["calls"].append(
                            dict(
                                layer=name,
                                input_shape=list(arguments[0].shape),
                                output_shape=list(result.shape),
                            )
                        )

                    return record

                handles = [
                    layer.register_forward_hook(hook(name))
                    for name, layer in layers.items()
                ]
                try:
                    actual = model.decode(latent, temb=temb, return_dict=False)[0]
                finally:
                    for handle in handles:
                        handle.remove()
                finish_case(args, row, actual, expected, reference_images)
                if not same_bits(actual.float(), torch.from_numpy(expected).to("cuda")):
                    raise ValueError(
                        "unchanged full native decoder differs from captured bytes"
                    )
            else:
                schemes = {
                    name: (
                        "temporal-f2-spatial-sfc46"
                        if label == "c256-hybrid" and layer.in_channels == 256
                        else "spatial-sfc46"
                    )
                    for name, layer in layers.items()
                }

                def progress():
                    save(path, report)
                    if row["calls"]:
                        print(
                            label,
                            "calls",
                            len(row["calls"]),
                            row["calls"][-1]["layer"],
                            flush=True,
                        )

                with use_product_backend("engine", args.library), modified(
                    model.decoder,
                    row,
                    schemes=schemes,
                    tile_batch=args.tile_batch,
                    progress=progress,
                ):
                    actual = model.decode(latent, temb=temb, return_dict=False)[0]
                finish_case(args, row, actual, expected, reference_images)
            inventory(row["calls"], capture.report["calls"])
            row["status"] = "complete"
            save(path, report)
            print("COMPLETE", label, row["image_vs_original"], flush=True)
            del actual
            gc.collect()
            torch.cuda.empty_cache()
        report["status"] = "complete"
        save(path, report)
    except Exception as error:
        report.update(
            status="failed", failure=dict(type=type(error).__name__, message=str(error))
        )
        if report["cases"] and report["cases"][-1]["status"] == "running":
            report["cases"][-1]["status"] = "failed"
        save(path, report)
        raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--capture-audit", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--expected-library-sha")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--tile-batch", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
