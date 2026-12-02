#!/usr/bin/env python3
"""Capture native LTX decoder activations from local pinned weights and RGB.

No network download or optimization. Complete-region samples are separate from
whole-decoder native output, and neither establishes target-chip performance.
"""

import argparse
import hashlib
from importlib.metadata import version
import inspect
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch
import torch.nn.functional as functional

from array_evidence_audit import digest
from convolution_regions import same_bits, sample
from video_input import load as load_video


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "Lightricks/LTX-Video-0.9.7-dev"
REVISION = "2101082f5eb5540770a2df43747feadb6f69b889"
PINNED_FILES = {
    "vae/config.json": "122ae7eafa88fe5c865fe48578bfc06c9330806c2cf75dc44d75a96877c4a746",
    "vae/diffusion_pytorch_model.safetensors": "3419989c7059923ee4134b858e0511d0b294a7c88b7745169763b37ebc4db7f0",
}
SOURCES = (
    "ltx_decoder_capture.py",
    "convolution_regions.py",
    "video_input.py",
    "array_evidence_audit.py",
)


def relative(directory, filename):
    path = Path(filename)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("capture attachment path escapes its declared directory")
    return directory / path


def settings(args):
    if (
        min(
            args.frames,
            args.source_height,
            args.source_width,
            args.height,
            args.width,
            args.samples,
        )
        < 1
        or args.frames % 8 != 1
        or args.height % 32
        or args.width % 32
    ):
        raise ValueError(
            "8n+1 frames, spatial output multiples of32 and positive source/sample sizes required"
        )
    for filename, expected in PINNED_FILES.items():
        path = args.checkpoint / filename
        if not path.is_file() or digest(path) != expected:
            raise ValueError(
                f"missing or changed pinned local checkpoint file: {filename}"
            )
    if args.parent is None:
        return None
    parent = json.loads((args.parent / "report.json").read_text())
    if (
        parent["status"] != "complete"
        or parent["checkpoint"]["revision"] != REVISION
        or parent["checkpoint"]["config_sha256"] != PINNED_FILES["vae/config.json"]
        or parent["checkpoint"]["weight_sha256"]
        != PINNED_FILES["vae/diffusion_pytorch_model.safetensors"]
    ):
        raise ValueError("weight parent must be a complete matching pinned capture")
    return parent


def save(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


@torch.inference_mode()
def capture(args):
    parent = settings(args)
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("committed clean experiment sources required")
    pixels, input_manifest, media = load_video(
        args.input,
        frames=args.frames,
        height=args.source_height,
        width=args.source_width,
    )
    if not torch.cuda.is_available():
        raise ValueError("native BF16 capture requires CUDA")
    from diffusers import AutoencoderKLLTXVideo

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    raw = torch.from_numpy(pixels.copy()).permute(0, 3, 1, 2).float()
    resized = (
        functional.interpolate(
            raw,
            size=(args.height, args.width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        .round()
        .clamp(0, 255)
        .byte()
    )
    values = (
        (resized.float() / 127.5 - 1)
        .permute(1, 0, 2, 3)[None]
        .to("cuda", torch.bfloat16)
    )
    args.output.mkdir(parents=True, exist_ok=False)
    installed = Path(inspect.getfile(AutoencoderKLLTXVideo))
    shutil.copyfile(installed, args.output / "installed_autoencoder_kl_ltx.py")
    for name in (media, "source.json", "frames.rgb"):
        shutil.copyfile(args.input / name, args.output / name)
    report = dict(
        schema=1,
        kind="ltx-native-convolution-capture",
        status="running",
        experiments=dict(commit=commit, dirty=False),
        source_sha256={name: digest(ROOT / "scripts" / name) for name in SOURCES},
        software={
            name: version(name)
            for name in ("torch", "numpy", "diffusers", "transformers")
        },
        gpu=torch.cuda.get_device_name(),
        checkpoint=dict(
            repository=REPOSITORY,
            revision=REVISION,
            config_sha256=PINNED_FILES["vae/config.json"],
            weight_sha256=PINNED_FILES["vae/diffusion_pytorch_model.safetensors"],
        ),
        original_media_manifest=input_manifest,
        original_frames_sha256=digest(args.input / "frames.rgb"),
        installed_source_sha256=digest(installed),
        settings=dict(
            frames=args.frames,
            height=args.height,
            width=args.width,
            source_height=args.source_height,
            source_width=args.source_width,
            posterior="mode",
            decoder_timestep=0,
            samples_per_call=args.samples,
            tf32=False,
            bf16_reduced_precision_reduction=False,
            preprocessing="CPU bilinear antialias resize, nearest-even uint8, FP32 /127.5-1, BF16 NCTHW",
            model_config=json.loads((args.checkpoint / "vae/config.json").read_text()),
        ),
        calls=[],
        limitations=[
            "Unmodified native decoder capture, not optimized execution or target-chip timing/energy.",
            "One media-test clip and deterministic regions are not representative generative-task evaluation.",
            "Different resolutions of the same clip are not independent input media.",
            "The pinned decoder is noncausal; actual parent-prepared temporal context is preserved.",
            "Only complete sampled output regions are attached; incomplete tails and other calls remain explicit.",
        ],
    )
    if parent is not None:
        report.update(
            parent_capture_sha256=digest(args.parent / "report.json"),
            parent_capture_name=args.parent.name,
        )
    path = args.output / "report.json"
    save(path, report)
    try:
        execute(args, report, parent, values, resized, AutoencoderKLLTXVideo)
    except Exception as error:
        report.update(
            status="failed", failure=dict(type=type(error).__name__, message=str(error))
        )
        save(path, report)
        raise


def execute(args, report, parent, values, resized, factory):
    path = args.output / "report.json"
    torch.cuda.reset_peak_memory_stats()
    model = (
        factory.from_pretrained(
            args.checkpoint,
            subfolder="vae",
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        .eval()
        .requires_grad_(False)
        .cuda()
    )
    latent = model.encode(values).latent_dist.mode()
    temb = torch.zeros(1, device="cuda", dtype=torch.bfloat16)
    baseline = model.decode(latent, temb=temb, return_dict=False)[0]
    if not torch.isfinite(baseline).all():
        raise ValueError("native decoder reference contains nonfinite values")
    if tuple(baseline.shape) != (1, 3, args.frames, args.height, args.width):
        raise ValueError("native decode shape disagrees with requested clip geometry")
    np.savez_compressed(
        args.output / "baseline.npz",
        rgb=resized.permute(0, 2, 3, 1).numpy(),
        latent=latent.float().cpu().numpy(),
        native_output=baseline.float().cpu().numpy(),
    )
    report["baseline"] = dict(
        arrays="baseline.npz",
        arrays_sha256=digest(args.output / "baseline.npz"),
        latent_shape=list(latent.shape),
        output_shape=list(baseline.shape),
    )
    save(path, report)
    print("encoded", list(latent.shape), "decoded", list(baseline.shape), flush=True)

    def recorder(name):
        def hook(layer, arguments, output):
            row, arrays = sample(
                layer,
                arguments[0],
                output,
                samples=args.samples,
                include_weights=parent is None,
            )
            row = {"layer": name, **row}
            if arrays:
                weight = layer.weight.detach().float().cpu().numpy()
                row["weight_sha256"] = hashlib.sha256(
                    np.ascontiguousarray(weight).tobytes()
                ).hexdigest()
                if parent is not None:
                    index = len(report["calls"])
                    previous = parent["calls"][index]
                    source = relative(args.parent, previous["arrays"])
                    if (
                        previous["layer"] != name
                        or previous["weight_sha256"] != row["weight_sha256"]
                        or digest(source) != previous["arrays_sha256"]
                    ):
                        raise ValueError(
                            "parent weight ownership/identity does not match the current call"
                        )
                    with np.load(source, allow_pickle=False) as saved:
                        if (
                            "weight" not in saved.files
                            or not np.array_equal(saved["weight"], weight)
                            or not np.array_equal(saved["bias"], arrays["bias"])
                        ):
                            raise ValueError(
                                "parent must own identical weight/bias arrays"
                            )
                    row.update(
                        parent_weight_arrays=previous["arrays"],
                        parent_weight_arrays_sha256=previous["arrays_sha256"],
                    )
                filename = f"call{len(report['calls']):03d}.npz"
                np.savez_compressed(args.output / filename, **arrays)
                row.update(
                    arrays=filename, arrays_sha256=digest(args.output / filename)
                )
            report["calls"].append(row)
            save(path, report)
            print(
                "call",
                len(report["calls"]) - 1,
                name,
                "samples",
                row["samples"],
                flush=True,
            )

        return hook

    handles = [
        layer.register_forward_hook(recorder(name))
        for name, layer in model.decoder.named_modules()
        if isinstance(layer, torch.nn.Conv3d)
    ]
    try:
        captured = model.decode(latent, temb=temb, return_dict=False)[0]
    finally:
        for handle in handles:
            handle.remove()
    if not same_bits(captured, baseline):
        raise ValueError("capture changed native full-decoder output")
    if parent is not None and len(report["calls"]) != len(parent["calls"]):
        raise ValueError("parent and current convolution inventories differ")
    report.update(
        status="complete",
        capture_matches_native=True,
        capture_matches_native_bytes=True,
        native_dense_macs=sum(row["macs"] for row in report["calls"]),
        sampled_calls=sum(bool(row["samples"]) for row in report["calls"]),
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
    )
    save(path, report)
    print("COMPLETE", len(report["calls"]), report["sampled_calls"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="local root containing pinned vae files",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="frames.rgb/source.json and original local media",
    )
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--source-height", type=int, default=256)
    parser.add_argument("--source-width", type=int, default=256)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument(
        "--parent",
        type=Path,
        help="optional complete capture owning unchanged weight arrays",
    )
    parser.add_argument("--output", type=Path, required=True)
    capture(parser.parse_args())


if __name__ == "__main__":
    main()
