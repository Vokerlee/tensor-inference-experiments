#!/usr/bin/env python3
"""Separate transformed-weight and activation errors in complete SANA decodes."""

import argparse
from contextlib import contextmanager, nullcontext
from functools import partial
import json
from pathlib import Path

from huggingface_hub import snapshot_download
import numpy as np
import torch

from activation_pilot import ENGINE, ROOT, digest, revision
from decoder_trial import run
from modern_models import SANA
from winograd_decoder_pilot import eligible
from winograd_factor_ablation import convolution, prepare


POLICIES = {
    "f4-float": (False, False),
    "f4-activation8": (True, False),
    "f4-weight8": (False, True),
    "f4-both8": (True, True),
}


@contextmanager
def changed(layers, prepared, record, *, activation, weight, tile_batch, observer):
    original = {name: layer.forward for name, layer in layers.items()}

    def replacement(name, layer):
        def forward(values):
            output, stats = convolution(values, prepared[name], layer.bias,
                                        quantize_activation=activation, quantize_weight=weight,
                                        tile_batch=tile_batch, padding=layer.padding[0], observer=observer)
            record["calls"].append({"layer": name, "input_shape": list(values.shape),
                                    "output_shape": list(output.shape), **stats})
            return output
        return forward

    try:
        for name, layer in layers.items():
            layer.forward = replacement(name, layer)
        yield
    finally:
        for name, layer in layers.items():
            layer.forward = original[name]


@torch.inference_mode()
def main():
    from diffusers import AutoencoderDC

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--case", action="append", choices=POLICIES)
    parser.add_argument("--tile-batch", type=int, default=64)
    parser.add_argument("--minimum-outputs", type=int, default=128)
    parser.add_argument("--observer", choices=("direct", "legacy-log"), default="direct")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.count, args.tile_batch, args.minimum_outputs) < 1:
        parser.error("positive input count, tile batch and minimum output channels required")
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    path = args.inputs / "inputs.npz"
    manifest = json.loads((args.inputs / "inputs.json").read_text())
    if manifest["status"] != "complete" or digest(path) != manifest["arrays_sha256"]:
        raise ValueError("complete unchanged captured inputs required")
    with np.load(path, allow_pickle=False) as arrays:
        inputs, reference = arrays["inputs"][:args.count].copy(), arrays["raw"][:args.count].copy()
    if len(inputs) != args.count:
        raise ValueError("not enough captured inputs")
    directory = Path(snapshot_download(SANA[0], revision=SANA[1], allow_patterns=["vae/*"]))
    model = AutoencoderDC.from_pretrained(directory, subfolder="vae", torch_dtype=torch.bfloat16)
    model.eval().requires_grad_(False).to("cuda")
    layers = {name: layer for name, layer in eligible(model.decoder).items()
              if layer.out_channels >= args.minimum_outputs}
    if not layers:
        raise ValueError("no eligible convolution selected")
    prepared = {name: prepare(layer.weight, tile=4, block=256) for name, layer in layers.items()}
    sources = (
        "winograd_factor_decoder.py", "winograd_factor_ablation.py", "decoder_trial.py",
        "integer_winograd.py", "winograd_reference.py", "winograd_streaming.py",
        "winograd_input_encoding.py", "winograd_decoder_pilot.py", "sana_decoder_feedback.py",
        "modern_models.py", "activation_pilot.py",
    )
    report = {
        "schema": 1, "kind": "winograd-factor-ablation", "model": "dc-ae-sana-decoder",
        "experiments": revision(ROOT), "engine": revision(ENGINE),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "checkpoint": {"repository": SANA[0], "revision": SANA[1],
                       "files_sha256": {str(p.relative_to(directory)): digest(p)
                                        for p in sorted((directory / "vae").glob("*")) if p.is_file()}},
        "inputs": manifest, "input_sha256": digest(path),
        "settings": {"count": args.count, "tile_batch": args.tile_batch, "tile": 4,
                     "observer": args.observer,
                     "minimum_outputs": args.minimum_outputs, "numerical_reduction_block": 256},
        "source_sha256": {name: digest(ROOT / "scripts" / name) for name in sources},
        "eligible_layers": list(layers),
        "limitations": [
            "Matched FP32 products isolate representation changes; this is not a physical FP32 K256 mode",
            "Runtime source quantization is disabled; only transformed operands change in each case",
            "INT8 weights use the same prepared per-column/K256 POT representation as prior controls",
            "Unquantized transformed coefficients remain FP32; output tiles return to original BF16 dtype",
            "Reused captured inputs and pixel fidelity do not establish independent task quality",
            "Each case is a separate research trial, not extra candidate products in a deployed controller",
            "GPU execution time and reference product counts are not target-chip cycles or energy",
        ],
    }
    contexts = {"original": lambda row: nullcontext()}
    for label in dict.fromkeys(args.case or POLICIES):
        activation, weight = POLICIES[label]
        contexts[label] = partial(changed, layers, prepared, activation=activation,
                                  weight=weight, tile_batch=args.tile_batch, observer=args.observer)

    def decode(values):
        return model.decode(torch.from_numpy(values).to("cuda", torch.bfloat16),
                            return_dict=False)[0].float().cpu().numpy()

    run(args.output, report, inputs, reference, decode, contexts)


if __name__ == "__main__":
    main()
