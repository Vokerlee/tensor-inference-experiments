#!/usr/bin/env python3
"""Screen temporal integer-transform weight eligibility on pinned video weights.

No activations are evaluated. Weight eligibility is necessary, not sufficient,
for a fast temporal path or acceptable network quality.
"""

import argparse
from math import ceil
from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors import safe_open
import torch
import torch.nn.functional as functional

from activation_pilot import ROOT, digest, revision, write_json
from exact_temporal_winograd import prepare
from profile_generative_decoders import MODELS
from winograd_input_encoding import scale_exponents
from winograd_reference import transform_weights, transforms


def quantized_weights(values: torch.Tensor, bits: int, block: int = 256):
    """Shared temporal-tap scales per physical reduction block/output column."""
    if (values.ndim != 3 or values.shape[0] != 3 or not torch.isfinite(values).all()
            or bits not in (6, 7, 8) or block not in (128, 256)):
        raise ValueError("three temporal taps, INT6/7/8 and physical K required")
    padded = functional.pad(values.float(), (0, 0, 0, (-values.shape[1]) % block))
    grouped = padded.reshape(3, -1, block, values.shape[-1])
    maximum = grouped.abs().amax((0, 2))
    exponent = scale_exponents(maximum, bits)
    scale = torch.ldexp(torch.ones_like(maximum), exponent)
    limit = (1 << (bits - 1)) - 1
    codes = (grouped / scale[None, :, None]).round().clamp(-limit, limit).to(torch.int8)
    return codes.reshape(padded.shape), exponent


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("wan22-ti2v", "ltx-video-097"), default="wan22-ti2v")
    parser.add_argument("--block", type=int, choices=(128, 256), default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    _, repository, checkpoint, _, _ = MODELS[args.model]
    path = Path(hf_hub_download(repository, "vae/diffusion_pytorch_model.safetensors", revision=checkpoint))
    report = {"schema": 1, "status": "running", "experiments": revision(ROOT),
              "model": args.model, "torch": torch.__version__, "device": "cpu",
              "checkpoint": {"repository": repository, "revision": checkpoint,
                             "weight_file_sha256": digest(path)},
              "source_sha256": {name: digest(ROOT / "scripts" / name) for name in (
                  "probe_temporal_weight_guard.py", "exact_temporal_winograd.py", "winograd_reference.py",
                  "winograd_input_encoding.py", "profile_generative_decoders.py")},
              "rows": [], "limitations": [
                  "Static pretrained weight screen only; no source activations or full output quality",
                  "Six/seven-bit codes occupy INT8 containers; no narrow-format bandwidth claim",
                  "Packed direct counts assume compatible scale alignment and two complete output frames",
                  "Causal padding, odd temporal tails and chunk boundaries require separate counts",
                  "No target latency, energy, programming cost or novelty established",
              ]}
    with safe_open(path, framework="pt", device="cpu") as archive:
        names = [name for name in archive.keys() if name.startswith("decoder.")
                 and archive.get_slice(name).get_shape()[-3:] == [3, 3, 3]]
        if not names:
            raise ValueError("no decoder 3x3x3 weight tensors found")
        for name in names:
            weight = archive.get_tensor(name).float()
            if weight.ndim != 5:
                continue
            outputs, channels = weight.shape[:2]
            temporal = weight.permute(2, 1, 3, 4, 0).reshape(3, channels * 9, outputs)[None]
            scheme = transforms(2, dtype=torch.float32)
            spatial = torch.stack([transform_weights(weight[:, :, tap], scheme)
                                   for tap in range(3)], dim=1)
            for layout, planes in (("temporal-only", temporal), ("spatial-f2-then-temporal", spatial)):
                reduction = planes.shape[2]
                groups = ceil(reduction / args.block)
                n_windows = ceil(outputs / 128)
                for bits in (6, 7, 8):
                    eligible = total = 0
                    for plane in planes:
                        codes, exponents = quantized_weights(plane, bits, args.block)
                        for first in range(0, outputs, 128):
                            prepared = prepare(codes[:, :, first:first + 128], exponents[:, first:first + 128], args.block)
                            eligible += int(prepared.eligible.sum())
                            total += prepared.eligible.numel()
                    row = {"layer": name, "weight_shape": list(weight.shape), "layout": layout,
                           "bits": bits, "K": args.block, "planes": len(planes),
                           "reduction": reduction, "output_windows": n_windows,
                           "eligible_plane_k_n_groups": eligible, "total_plane_k_n_groups": total,
                           "packed_direct_vectors_per_two_frames_per_n_window": 2 * len(planes) * ceil(3 * reduction / args.block),
                           "all_fast_vectors_per_two_frames_per_n_window": 4 * len(planes) * groups,
                           "source_eligibility_unknown": True}
                    report["rows"].append(row)
                    write_json(args.output, report)
            print(name, outputs, channels, flush=True)
    report["status"] = "complete"
    write_json(args.output, report)


if __name__ == "__main__":
    main()
