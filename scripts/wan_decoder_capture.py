#!/usr/bin/env python3
"""Capture real encoded-video Wan causal chunks and bounded temporal samples."""

import argparse
import inspect
import json
from math import prod
from pathlib import Path
import shutil

from huggingface_hub import snapshot_download
import numpy as np
import torch

from activation_pilot import ENGINE, ROOT, digest, revision, write_json
from causal_video_samples import padded_source, temporal_pairs
from profile_generative_decoders import MODELS


@torch.inference_mode()
def main():
    from diffusers import AutoencoderKLWan

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="directory with frames.rgb and source.json")
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--sample-rows", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (min(args.frames, args.height, args.width, args.sample_rows) < 1
            or args.frames % 4 != 1 or args.height % 16 or args.width % 16):
        parser.error("4n+1 frames, spatial multiples of16 and positive sample rows required")
    frame_path = args.input / "frames.rgb"
    pixels = np.fromfile(frame_path, dtype=np.uint8)
    if pixels.size != args.frames * args.height * args.width * 3:
        raise ValueError("raw RGB input size differs from declared frame geometry")
    pixels = pixels.reshape(args.frames, args.height, args.width, 3)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    _, repository, checkpoint, _, _ = MODELS["wan22-ti2v"]
    directory = Path(snapshot_download(repository, revision=checkpoint, allow_patterns=["vae/*"],
                                       local_files_only=True))
    model = AutoencoderKLWan.from_pretrained(directory, subfolder="vae", torch_dtype=torch.bfloat16)
    model.eval().requires_grad_(False).to("cuda")
    source_code = Path(inspect.getfile(AutoencoderKLWan))
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": 1, "kind": "wan-real-video-causal-capture", "status": "running",
        "experiments": revision(ROOT), "engine": revision(ENGINE),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "checkpoint": {"repository": repository, "revision": checkpoint,
                       "files_sha256": {str(p.relative_to(directory)): digest(p)
                                        for p in sorted((directory / "vae").glob("*")) if p.is_file()}},
        "settings": {"frames": args.frames, "height": args.height, "width": args.width,
                     "sample_rows": args.sample_rows, "latent": "encoded posterior mode",
                     "input_conversion": "RGB uint8 -> FP32 /127.5 -1 -> BF16 NCTHW",
                     "tf32": False, "bf16_reduced_precision_reduction": False},
        "input": {"source": json.loads((args.input / "source.json").read_text()),
                  "frames_sha256": digest(frame_path)},
        "source_sha256": {name: digest(ROOT / "scripts" / name) for name in (
            "wan_decoder_capture.py", "causal_video_samples.py", "profile_generative_decoders.py",
            "activation_pilot.py")},
        "installed_vae_source_sha256": digest(source_code), "calls": [],
        "limitations": [
            "One short media-test clip is a feasibility witness, not a representative video dataset",
            "Spatial resize may distort aspect ratio; source and exact decoded RGB bytes are retained",
            "Only pairs within each native call are captured; cross-call lookahead is not assumed",
            "Deterministic spatial samples do not establish full-network eligibility or task quality",
            "Unmodified full-network output is retained; no optimization is applied in this capture",
            "Dense MAC counts and GPU execution are not target-chip energy or cycle measurements",
        ],
    }
    path = args.output / "report.json"
    for name in ("bear.mp4", "source.json", "frames.rgb"):
        shutil.copyfile(args.input / name, args.output / name)
    shutil.copyfile(source_code, args.output / "installed_autoencoder_kl_wan.py")
    write_json(path, report)
    values = torch.from_numpy(pixels.copy()).float().div(127.5).sub(1)
    values = values.permute(3, 0, 1, 2)[None].to("cuda", torch.bfloat16)
    latent = model.encode(values).latent_dist.mode()
    print("encoded", list(latent.shape), flush=True)
    baseline = model.decode(latent, return_dict=False)[0]
    np.savez_compressed(args.output / "baseline.npz", pixels=pixels,
                        latent=latent.float().cpu().numpy(), raw=baseline.float().cpu().numpy())
    report["baseline"] = {"arrays": "baseline.npz", "sha256": digest(args.output / "baseline.npz"),
                          "latent_shape": list(latent.shape), "output_shape": list(baseline.shape)}
    write_json(path, report)

    def recorder(name):
        def hook(layer, inputs, kwargs, output):
            values = inputs[0] if inputs else kwargs["x"]
            cache = inputs[1] if len(inputs) > 1 else kwargs.get("cache_x")
            candidate = (layer.kernel_size == (3, 3, 3) and layer.stride == (1, 1, 1)
                         and layer.dilation == (1, 1, 1) and layer.groups == 1)
            row = {"layer": name, "input_shape": list(values.shape),
                   "cache_shape": list(cache.shape) if cache is not None else None,
                   "output_shape": list(output.shape), "kernel": list(layer.kernel_size),
                   "stride": list(layer.stride), "dilation": list(layer.dilation),
                   "groups": layer.groups,
                   "dense_macs": output.numel() * layer.in_channels // layer.groups * prod(layer.kernel_size),
                   "temporal_candidate": candidate, "native_pairs": output.shape[2] // 2 if candidate else 0,
                   "unpaired_output_frames": output.shape[2] % 2 if candidate else 0}
            if candidate:
                source = padded_source(values, cache, layer._padding)
                samples, positions = temporal_pairs(source, output.shape, args.sample_rows)
                row["padded_shape"] = list(source.shape)
                row["sample_shape"] = list(samples.shape)
                if samples.shape[0]:
                    arrays_name = f"samples/call-{len(report['calls']):04d}.npz"
                    sample_path = args.output / arrays_name
                    sample_path.parent.mkdir(exist_ok=True)
                    np.savez_compressed(sample_path, source=samples.float().cpu().numpy(),
                                        positions=positions.cpu().numpy())
                    row.update(arrays=arrays_name, arrays_sha256=digest(sample_path))
            report["calls"].append(row)
            write_json(path, report)
        return hook

    handles = [layer.register_forward_hook(recorder(name), with_kwargs=True)
               for name, layer in model.decoder.named_modules() if isinstance(layer, torch.nn.Conv3d)]
    try:
        captured = model.decode(latent, return_dict=False)[0]
    finally:
        for handle in handles:
            handle.remove()
    if not torch.equal(captured, baseline):
        raise ValueError("capture changed unmodified native full-video output")
    report.update(status="complete", capture_matches_native=True)
    write_json(path, report)
    print("complete", len(report["calls"]), "convolution calls", flush=True)


if __name__ == "__main__":
    main()
