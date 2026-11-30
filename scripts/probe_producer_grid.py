#!/usr/bin/env python3
"""Compare producer-grid alignment on a real SANA decoder input/operator subset.

This CPU-capable probe isolates numerical mechanisms; it is neither complete
decoder quality nor hardware latency/energy. Captured inputs are reused.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from activation_pilot import ENGINE, ROOT, digest, revision, write_json
from integer_winograd import convolution as post_transform, prepare
from modern_models import SANA
from producer_grid_convolution import convolution
from sana_decoder_feedback import metrics
from winograd_reference import transform_weights, transforms


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--outputs", type=int, default=128)
    parser.add_argument("--tile-batch", type=int, default=16)
    parser.add_argument("--origin", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.outputs <= 1024 or min(args.count, args.tile_batch) < 1:
        parser.error("positive counts and at most1024 output channels required")
    torch.set_num_threads(4)
    source = args.inputs / "inputs.npz"
    manifest = json.loads((args.inputs / "inputs.json").read_text())
    if manifest["status"] != "complete" or digest(source) != manifest["arrays_sha256"]:
        raise ValueError("complete and unchanged captured source required")
    with np.load(source, allow_pickle=False) as arrays:
        values = torch.from_numpy(arrays["inputs"][:args.count].copy()).float()
    if len(values) != args.count:
        raise ValueError("requested more captured inputs than available")
    checkpoint = Path(hf_hub_download(SANA[0], "vae/diffusion_pytorch_model.safetensors",
                                       revision=SANA[1]))
    with safe_open(checkpoint, framework="pt", device="cpu") as weights:
        weight = weights.get_tensor("decoder.conv_in.weight")[:args.outputs].float()
        bias = weights.get_tensor("decoder.conv_in.bias")[:args.outputs].float()
    args.output.mkdir(parents=True, exist_ok=False)
    original = functional.conv2d(values, weight, bias, padding=1)
    np.savez_compressed(args.output / "reference.npz", output=original.numpy())
    report = {
        "schema": 1, "status": "running", "model": "dc-ae-sana-decoder-input-convolution",
        "scope": "first convolution only, first requested output channels, reused latent inputs",
        "experiments": revision(ROOT), "engine": revision(ENGINE),
        "torch": torch.__version__, "device": "cpu", "settings": vars(args).copy(),
        "input_shape": list(values.shape), "output_shape": list(original.shape),
        "checkpoint": {"repository": SANA[0], "revision": SANA[1],
                       "weight_file_sha256": digest(checkpoint)},
        "capture": manifest, "input_sha256": digest(source),
        "source_sha256": {name: digest(ROOT / "scripts" / name) for name in (
            "probe_producer_grid.py", "producer_grid.py", "producer_grid_winograd.py",
            "producer_grid_convolution.py", "winograd_input_encoding.py", "integer_winograd.py",
            "winograd_reference.py", "winograd_streaming.py", "sana_decoder_feedback.py")},
        "reference_sha256": digest(args.output / "reference.npz"), "cases": [],
        "limitations": [
            "Not a complete decoder, denoiser or task-quality evaluation",
            "Only the first convolution and a declared output-channel prefix are tested",
            "Source-grid codes are logical INT4/8 in byte containers, not physically packed",
            "Materialized source/window buffers are numerical oracle temporaries",
            "CPU execution time and logical payload counts are not hardware energy or cycles",
            "Quantization-before-lowering and integer Winograd are established baselines",
        ],
    }
    report["settings"] = {key: str(value) if isinstance(value, Path) else value
                          for key, value in report["settings"].items()}

    def record(name: str, result: torch.Tensor, stats: dict, control=None) -> None:
        path = args.output / f"{name}.npz"
        np.savez_compressed(path, output=result.numpy())
        row = {"name": name, "vs_original": metrics(result.numpy(), original.numpy()),
               "statistics": stats, "array": path.name, "array_sha256": digest(path)}
        if control is not None:
            row["vs_same_source_float_transform"] = metrics(result.numpy(), control.numpy())
        report["cases"].append(row)
        write_json(args.output / "report.json", report)
        print(name, row["vs_original"], flush=True)

    for tile in (2, 4):
        prepared = prepare(transform_weights(weight, transforms(tile, dtype=torch.float32)), 256)
        result, stats = post_transform(values, prepared, bias, tile=tile, tile_batch=args.tile_batch)
        record(f"f{tile}-post-int8", result, stats)
        for spatial in (2, 4, 8):
            options = {"tile": tile, "source_group": 32, "spatial": spatial, "origin": args.origin,
                       "tile_batch": args.tile_batch}
            control, stats = convolution(values, prepared, bias, floating_control=True, **options)
            record(f"f{tile}-grid{spatial}-float", control, stats)
            for working_bits in (16, 24):
                result, stats = convolution(values, prepared, bias, working_bits=working_bits, **options)
                record(f"f{tile}-grid{spatial}-w{working_bits}", result, stats, control)
    report["status"] = "complete"
    write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
