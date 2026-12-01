#!/usr/bin/env python3
"""Screen current encoded-video INT6/7/8 samples and prepared temporal weights."""

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
import numpy as np
from safetensors import safe_open
import torch

from activation_pilot import ROOT, digest, revision, write_json
from exact_temporal_winograd import prepare
from probe_temporal_weight_guard import quantized_weights
from temporal_source_screen import conditional_work, encode_source, inspect_source


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    capture_path = args.capture / "report.json"
    capture = json.loads(capture_path.read_text())
    if capture["status"] != "complete" or not capture["capture_matches_native"]:
        raise ValueError("complete native-preserving video capture required")
    checkpoint = capture["checkpoint"]
    weights_path = Path(hf_hub_download(checkpoint["repository"],
                                       "vae/diffusion_pytorch_model.safetensors",
                                       revision=checkpoint["revision"], local_files_only=True))
    if digest(weights_path) != checkpoint["files_sha256"]["vae/diffusion_pytorch_model.safetensors"]:
        raise ValueError("checkpoint weights differ from native capture")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": 1, "kind": "wan-temporal-source-screen", "status": "running",
        "experiments": revision(ROOT), "torch": torch.__version__, "device": "cpu",
        "capture_sha256": digest(capture_path), "checkpoint": checkpoint,
        "source_sha256": {name: digest(ROOT / "scripts" / name) for name in (
            "probe_wan_temporal_source.py", "temporal_source_screen.py", "exact_temporal_winograd.py",
            "probe_temporal_weight_guard.py", "winograd_input_encoding.py", "activation_pilot.py")},
        "settings": {"K": 256, "N": 128, "source_bits": [6, 7, 8], "weight_bits": [6, 7, 8],
                     "layout": "temporal-only; spatial taps flattened C/ky/kx within each frame"},
        "rows": [], "masks": [],
        "limitations": [
            "Sampled row/K/N choices are not a realizable compacted matrix schedule",
            "No whole-network optimization or changed-output quality is measured here",
            "INT6/7 values occupy INT8 containers; no narrower-mode throughput is assumed",
            "Weight scales are shared across three taps; source scales are current per-frame/K",
            "Known source-zero products are removed from the direct comparator",
            "Weight-zero products, setup, transform, metadata, banking, output and programming costs remain unpriced",
            "Temporal coefficients require four stored weight planes instead of three",
            "Source sample fractions are not full-network prevalence or energy savings",
        ],
    }
    path = args.output / "report.json"
    write_json(path, report)
    calls = [(index, row) for index, row in enumerate(capture["calls"]) if "arrays" in row]
    layers = dict.fromkeys(row["layer"] for _, row in calls)
    with safe_open(weights_path, framework="pt", device="cpu") as archive:
        for layer_index, name in enumerate(layers):
            # Native model was loaded in BF16 before the checkpoint's FP32
            # coefficients entered any numerical comparisons.
            weight = archive.get_tensor(f"decoder.{name}.weight").bfloat16().float()
            if weight.ndim != 5 or weight.shape[-3:] != (3, 3, 3):
                raise ValueError("sampled layer does not have dense temporal 3x3x3 weights")
            outputs = weight.shape[0]
            temporal = weight.permute(2, 1, 3, 4, 0).reshape(3, -1, outputs)
            masks = {}
            for bits in (6, 7, 8):
                codes, exponent = quantized_weights(temporal, bits)
                windows = []
                for first in range(0, outputs, 128):
                    windows.append(prepare(codes[:, :, first:first + 128],
                                           exponent[:, first:first + 128]).eligible)
                masks[bits] = torch.stack(windows, dim=-1)
            saved = {f"weight_{bits}": mask.numpy() for bits, mask in masks.items()}
            for index, call in calls:
                if call["layer"] != name:
                    continue
                sample_path = args.capture / call["arrays"]
                if digest(sample_path) != call["arrays_sha256"]:
                    raise ValueError("captured source sample changed")
                with np.load(sample_path, allow_pickle=False) as arrays:
                    source = torch.from_numpy(arrays["source"].copy())
                for pair, values in enumerate(source):
                    for bits in (6, 7, 8):
                        codes, exponent = encode_source(values, bits)
                        eligible, direct, fast = inspect_source(codes, exponent)
                        prefix = f"call_{index}_pair_{pair}_a{bits}"
                        for label, tensor in (("eligible", eligible), ("direct", direct), ("fast", fast)):
                            saved[f"{prefix}_{label}"] = tensor.numpy()
                        for weight_bits, mask in masks.items():
                            report["rows"].append({
                                "call_index": index, "pair": pair, "layer": name,
                                "activation_bits": bits, "weight_bits": weight_bits,
                                **conditional_work(eligible, direct, fast, mask),
                            })
            arrays_path = args.output / f"layer-{layer_index:03d}.npz"
            np.savez_compressed(arrays_path, **saved)
            report["masks"].append({"layer": name, "arrays": str(arrays_path.resolve().relative_to(ROOT)),
                                    "arrays_sha256": digest(arrays_path)})
            write_json(path, report)
            print(name, "preserved", flush=True)
    report["status"] = "complete"
    write_json(path, report)


if __name__ == "__main__":
    main()
