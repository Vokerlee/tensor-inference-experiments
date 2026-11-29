#!/usr/bin/env python3
"""Profile actual image/video decoder shapes without loading checkpoint weights."""

import argparse
import json
from math import prod
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from activation_pilot import ENGINE, ROOT, digest, revision, write_json
from convolution_geometry import MatrixCounter, attention_counter
from modern_models import SANA, snapshot


MODELS = {
    "sana-sprint": ("AutoencoderDC", *SANA, (1, 32, 32, 32), False),
    "sdxl": ("AutoencoderKL", "stabilityai/stable-diffusion-xl-base-1.0",
             "462165984030d82259a11f4367a4eed129e94a7b", (1, 4, 128, 128), False),
    "ltx-video-097": ("AutoencoderKLLTXVideo", "Lightricks/LTX-Video-0.9.7-dev",
                      "2101082f5eb5540770a2df43747feadb6f69b889", (1, 128, 3, 8, 8), True),
    "wan22-ti2v": ("AutoencoderKLWan", "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                   "b8fff7315c768468a5333511427288870b2e9635", (1, 48, 3, 16, 16), False),
}


def inventory(decoder, execute) -> dict:
    calls = []

    def capture(name):
        def hook(layer, inputs, output):
            dimensions = len(layer.kernel_size)
            kernel = list(layer.kernel_size)
            dense_unit_stride = (layer.groups == 1 and all(s == 1 for s in layer.stride)
                                 and all(d == 1 for d in layer.dilation))
            spatial_candidate = dense_unit_stride and kernel[-2:] == [3, 3]
            calls.append({
                "name": name, "kind": type(layer).__name__, "dimensions": dimensions,
                "input_shape": list(inputs[0].shape), "output_shape": list(output.shape),
                "channels": layer.in_channels, "outputs": layer.out_channels,
                "groups": layer.groups, "kernel": kernel, "stride": list(layer.stride),
                "dilation": list(layer.dilation), "module_padding": list(layer.padding),
                "macs": output.numel() * (layer.in_channels // layer.groups) * prod(kernel),
                "spatial_winograd_shape_candidate": spatial_candidate,
                "full_3d_winograd_shape_candidate": spatial_candidate and dimensions == 3
                                                    and kernel[0] == 3,
            })
        return hook

    handles = [layer.register_forward_hook(capture(name))
               for name, layer in decoder.named_modules()
               if isinstance(layer, (torch.nn.Conv2d, torch.nn.Conv3d))]
    try:
        with MatrixCounter() as matrix, attention_counter(matrix) as attention:
            output = execute()
    finally:
        for handle in handles:
            handle.remove()
    convolution_macs = sum(call["macs"] for call in calls)
    denominator = convolution_macs + matrix.macs + attention["macs"]
    with FlopCounterMode(display=False) as counter:
        second = execute()
    if list(second.shape) != list(output.shape) or counter.get_total_flops() != 2 * denominator:
        raise ValueError(f"dispatch FLOPs {counter.get_total_flops()} != {2 * denominator} "
                         "or output shape changed; include the complete executed decode path")
    return {
        "output_shape": list(output.shape), "convolution_calls": calls,
        "convolution_macs": convolution_macs,
        "explicit_matrix_macs": matrix.macs, "attention_macs": attention["macs"],
        "matrix_and_convolution_macs": denominator,
        "spatial_winograd_shape_candidate_macs": sum(
            row["macs"] for row in calls if row["spatial_winograd_shape_candidate"]),
        "full_3d_winograd_shape_candidate_macs": sum(
            row["macs"] for row in calls if row["full_3d_winograd_shape_candidate"]),
        "independent_dispatch_flops": counter.get_total_flops(),
    }


@torch.inference_mode()
def main():
    import diffusers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--latent-shape", type=int, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    class_name, repository, checkpoint, default_shape, conditioned = MODELS[args.model]
    shape = tuple(args.latent_shape or default_shape)
    if len(shape) != len(default_shape) or min(shape) < 1 or shape[1] != default_shape[1]:
        parser.error("positive latent shape with the model's channel/dimension contract required")
    directory = snapshot(repository, checkpoint, config_only=True)
    configuration_path = directory / "vae/config.json"
    configuration = json.loads(configuration_path.read_text())
    factory = getattr(diffusers, class_name)
    with torch.device("meta"):
        model = factory.from_config(configuration).eval().requires_grad_(False).to(dtype=torch.bfloat16)
        values = torch.empty(shape, dtype=torch.bfloat16)
        options = {"temb": torch.zeros(shape[0])} if conditioned else {}
        # Some models execute post_quant_conv outside model.decoder. Observe the
        # entire VAE; encoder modules register no events during a decode call.
        geometry = inventory(model,
                             lambda: model.decode(values, return_dict=False, **options)[0])
    record = {
        "schema": 1, "model": args.model, "scope": "decoder only; shape-only meta execution",
        "checkpoint": {"repository": repository, "revision": checkpoint, "weights_loaded": False,
                       "config_sha256": digest(configuration_path), "configuration": configuration},
        "latent_shape": list(shape), "timestep_condition_supplied": conditioned,
        "parameter_elements_decoder": sum(p.numel() for p in model.decoder.parameters()),
        "experiments": revision(ROOT), "engine": revision(ENGINE),
        "torch": torch.__version__, "diffusers": diffusers.__version__,
        "source_sha256": {name: digest(ROOT / "scripts" / name) for name in (
            "profile_generative_decoders.py", "convolution_geometry.py", "modern_models.py",
            "activation_pilot.py")}, "geometry": geometry,
        "limitations": [
            "No weights, activation distributions, quality, latency or energy measured",
            "Shape eligibility does not verify quantization accuracy or transform/buffer efficiency",
            "Decoder-only denominator excludes denoiser, text encoder and other pipeline components",
            "Causal caches and repeated module calls are retained as separate executed events",
            "Module padding may differ from internal causal/feature-cache padding",
            "Independent dispatch FLOPs check dense mathematical work, not physical bank transactions",
        ],
    }
    write_json(args.output, record)
    denominator = geometry["matrix_and_convolution_macs"]
    print(args.model, "output", geometry["output_shape"], "decoder MACs", denominator,
          "spatial candidate share", geometry["spatial_winograd_shape_candidate_macs"] / denominator,
          "3D candidate share", geometry["full_3d_winograd_shape_candidate_macs"] / denominator)


if __name__ == "__main__":
    main()
