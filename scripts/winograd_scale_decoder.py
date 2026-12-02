#!/usr/bin/env python3
"""Compare scale formats at fixed INT8 K256 on complete captured SANA decodes."""

import argparse
from contextlib import contextmanager, nullcontext
from functools import partial
import json
from pathlib import Path

from huggingface_hub import snapshot_download
import numpy as np
import torch

from activation_pilot import ENGINE, ROOT, digest, revision
from block_scale_formats import FORMATS
from decoder_trial import run
from modern_models import SANA
from scaled_winograd import convolution, prepare
from winograd_decoder_pilot import eligible


@contextmanager
def changed(
    layers,
    record,
    *,
    activation_format,
    weight_format,
    tile,
    tile_batch,
    scheme_factory=None,
    prepare_fn=None,
    convolution_fn=None,
):
    prepare_filter = prepare if prepare_fn is None else prepare_fn
    convolve = convolution if convolution_fn is None else convolution_fn
    original = {name: layer.forward for name, layer in layers.items()}
    prepared = {
        name: prepare_filter(
            layer.weight,
            format=weight_format,
            tile=tile,
            scheme=None if scheme_factory is None else scheme_factory(layer.weight),
        )
        for name, layer in layers.items()
    }
    record["prepared_weight_geometry"] = [
        {
            "layer": name,
            "planes": value.weights.codes.shape[0],
            "code_bytes": value.weights.codes.numel(),
            "scale_bytes": value.weights.scales.numel()
            * value.weights.scales.element_size(),
        }
        for name, value in prepared.items()
    ]

    def replacement(name, layer):
        def forward(values):
            output, stats = convolve(
                values,
                prepared[name],
                layer.bias,
                format=activation_format,
                tile_batch=tile_batch,
                padding=layer.padding[0],
            )
            record["calls"].append(
                {
                    "layer": name,
                    "input_shape": list(values.shape),
                    "output_shape": list(output.shape),
                    **stats,
                }
            )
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
    parser.add_argument("--format", action="append", choices=FORMATS)
    parser.add_argument(
        "--weight-format",
        choices=FORMATS,
        help="override weight format; default matches each activation format",
    )
    parser.add_argument("--tile", type=int, choices=(2, 4), default=4)
    parser.add_argument("--tile-batch", type=int, default=64)
    parser.add_argument("--minimum-outputs", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.count, args.tile_batch, args.minimum_outputs) < 1:
        parser.error("positive count, tile batch and minimum output channels required")
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    path = args.inputs / "inputs.npz"
    manifest = json.loads((args.inputs / "inputs.json").read_text())
    if manifest["status"] != "complete" or digest(path) != manifest["arrays_sha256"]:
        raise ValueError("complete unchanged captured inputs required")
    with np.load(path, allow_pickle=False) as arrays:
        inputs, reference = (
            arrays["inputs"][: args.count].copy(),
            arrays["raw"][: args.count].copy(),
        )
    if len(inputs) != args.count:
        raise ValueError("not enough captured inputs")
    directory = Path(
        snapshot_download(
            SANA[0], revision=SANA[1], allow_patterns=["vae/*"], local_files_only=True
        )
    )
    model = AutoencoderDC.from_pretrained(
        directory, subfolder="vae", torch_dtype=torch.bfloat16
    )
    model.eval().requires_grad_(False).to("cuda")
    layers = {
        name: layer
        for name, layer in eligible(model.decoder).items()
        if layer.out_channels >= args.minimum_outputs
    }
    if not layers:
        raise ValueError("no eligible convolution selected")
    sources = (
        "winograd_scale_decoder.py",
        "scaled_winograd.py",
        "block_scale_formats.py",
        "decoder_trial.py",
        "winograd_streaming.py",
        "winograd_reference.py",
        "winograd_decoder_pilot.py",
        "sana_decoder_feedback.py",
        "modern_models.py",
        "activation_pilot.py",
    )
    report = {
        "schema": 1,
        "kind": "winograd-scale-format",
        "model": "dc-ae-sana-decoder",
        "experiments": revision(ROOT),
        "engine": revision(ENGINE),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "checkpoint": {
            "repository": SANA[0],
            "revision": SANA[1],
            "files_sha256": {
                str(p.relative_to(directory)): digest(p)
                for p in sorted((directory / "vae").glob("*"))
                if p.is_file()
            },
        },
        "inputs": manifest,
        "input_sha256": digest(path),
        "settings": {
            "count": args.count,
            "tile_batch": args.tile_batch,
            "tile": args.tile,
            "minimum_outputs": args.minimum_outputs,
            "K": 256,
            "N": 128,
        },
        "source_sha256": {name: digest(ROOT / "scripts" / name) for name in sources},
        "eligible_layers": list(layers),
        "limitations": [
            "Established scale-format baselines, not a new quantization algorithm",
            "All codes are INT8; exact integer products use a BF16/FP32 numerical oracle",
            "Scales are FP32 tensors; 16/19/32-bit metadata counts are conditional logical formats",
            "Input/output transforms remain FP32; source-storage quantization is disabled",
            "FP64 observer and reference division need separate finite-hardware implementation",
            "Pixel fidelity on reused inputs is not independent task quality",
            "No measured GPU runtime is interpreted as target-chip latency or energy",
        ],
    }
    contexts = {"original": lambda row: nullcontext()}
    for format in dict.fromkeys(args.format or FORMATS):
        weight_format = args.weight_format or format
        contexts[f"f{args.tile}-a-{format}-w-{weight_format}"] = partial(
            changed,
            layers,
            activation_format=format,
            weight_format=weight_format,
            tile=args.tile,
            tile_batch=args.tile_batch,
        )

    def decode(values):
        return (
            model.decode(
                torch.from_numpy(values).to("cuda", torch.bfloat16), return_dict=False
            )[0]
            .float()
            .cpu()
            .numpy()
        )

    run(args.output, report, inputs, reference, decode, contexts)


if __name__ == "__main__":
    main()
