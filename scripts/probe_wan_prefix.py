#!/usr/bin/env python3
"""Negate a future latent chunk and replay full native/modified Wan outputs."""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download
import numpy as np
import torch

from activation_pilot import ROOT, ENGINE, digest, revision, write_json
from temporal_convolution import prepare
from video_prefix import compare
from wan_temporal_decoder import changed


@torch.inference_mode()
def main():
    from diffusers import AutoencoderKLWan

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--policy", choices=("native", "auto7", "auto6", "common1-nearest"), action="append")
    parser.add_argument("--tile-batch", type=int, default=1024)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    capture = json.loads((args.capture / "report.json").read_text())
    if (capture["status"] != "complete" or args.tile_batch < 1
            or digest(args.capture / "baseline.npz") != capture["baseline"]["sha256"]):
        raise ValueError("complete unchanged native capture and positive tile batch required")
    with np.load(args.capture / "baseline.npz", allow_pickle=False) as data:
        latent = torch.from_numpy(data["latent"].copy()).to("cuda", torch.bfloat16)
        native = data["raw"].copy()
    if latent.shape != (1, 48, 3, 16, 16) or native.shape != (1, 3, 9, 256, 256):
        raise ValueError("this witness uses the recorded three-chunk256-square Wan geometry")
    altered = latent.clone()
    altered[:, :, 2:] *= -1
    if torch.equal(altered, latent):
        raise ValueError("latent suffix intervention is vacuous")
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    checkpoint = capture["checkpoint"]
    directory = Path(snapshot_download(checkpoint["repository"], revision=checkpoint["revision"],
                                       allow_patterns=["vae/*"], local_files_only=True))
    if any(digest(directory / name) != sha for name, sha in checkpoint["files_sha256"].items()):
        raise ValueError("checkpoint changed")
    model = AutoencoderKLWan.from_pretrained(directory, subfolder="vae", torch_dtype=torch.bfloat16)
    model.eval().requires_grad_(False).to("cuda")
    layers = {name: layer for name, layer in model.decoder.named_modules()
              if isinstance(layer, torch.nn.Conv3d) and layer.kernel_size == (3, 3, 3)
              and layer.stride == layer.dilation == (1, 1, 1) and layer.groups == 1}
    prepared = {name: prepare(layer.weight, bits=7) for name, layer in layers.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"kind": "wan-external-latent-prefix-witness", "status": "running",
              "experiments": revision(ROOT), "engine": revision(ENGINE), "checkpoint": checkpoint,
              "capture_sha256": digest(args.capture / "report.json"), "torch": torch.__version__,
              "settings": {"intervention": "negate latent frame2, keep complete shapes and first2 latent frames",
                           "unchanged_output_frames": 5, "tile_batch": args.tile_batch, "weight_bits": 7},
              "source_sha256": {name: digest(ROOT / "scripts" / name) for name in (
                  "probe_wan_prefix.py", "video_prefix.py", "wan_temporal_decoder.py",
                  "temporal_convolution.py", "causal_video_samples.py", "headroom_temporal.py",
                  "temporal_source_screen.py", "exact_temporal_winograd.py", "zero_aware_temporal.py",
                  "common_scale_source.py", "producer_grid_winograd.py", "winograd_input_encoding.py",
                  "probe_temporal_weight_guard.py", "winograd_streaming.py", "activation_pilot.py")},
              "cases": [], "limitations": [
                  "One intervention witnesses external chunk-prefix behavior, not all-input causality",
                  "Within a supplied four-frame tile the precision decision may add dependencies",
                  "Same total shapes avoid changing convolution algorithms through prefix truncation",
                  "Numerical dependency tests do not price buffering latency or target-chip execution",
              ]}
    path = args.output / "report.json"
    write_json(path, report)
    for policy in dict.fromkeys(args.policy or ["native", "auto7", "auto6", "common1-nearest"]):
        case = {"case": policy, "status": "running", "trajectories": []}
        report["cases"].append(case)
        write_json(path, report)
        outputs = []
        for label, values in (("original", latent), ("modified", altered)):
            record = {"case": policy + "-" + label, "calls": []}
            if policy == "native":
                output = model.decode(values, return_dict=False)[0]
            else:
                minimum = int(policy[-1]) if policy.startswith("auto") else None
                with changed(layers, prepared, record, bits=8, tile_batch=args.tile_batch,
                             force_direct=False, zero_aware=True, minimum_bits=minimum,
                             singleton_bits=None, headroom_policy="dynamic",
                             common_scale_spread=1 if minimum is None else None,
                             common_scale_boundary="nearest" if minimum is None else "containing"):
                    output = model.decode(values, return_dict=False)[0]
            outputs.append(output.float().cpu().numpy())
            case["trajectories"].append(record)
        if policy == "native" and not np.array_equal(outputs[0], native):
            raise ValueError("native reference changed")
        case["prefix"] = compare(*outputs, frames=5)
        if policy != "native":
            first, second = case["trajectories"]
            if len(first["calls"]) != 90 or len(second["calls"]) != 90:
                raise ValueError("complete native modified-call scope required")
            if first["calls"][:60] != second["calls"][:60]:
                raise ValueError("first two native chunks changed controller counters")
            case["prefix_controller_calls_identical"] = 60
        arrays = args.output / (policy + ".npz")
        np.savez_compressed(arrays, original=outputs[0], modified=outputs[1])
        case.update(status="complete", arrays=str(arrays.resolve().relative_to(ROOT)),
                    arrays_sha256=digest(arrays))
        write_json(path, report)
        print(policy, case["prefix"], flush=True)
    report["status"] = "complete"
    write_json(path, report)


if __name__ == "__main__":
    main()
