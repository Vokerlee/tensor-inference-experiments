#!/usr/bin/env python3
"""Profile denoiser/decoder work and explicit step/guidance scenarios on meta.

No checkpoint weights, distributions, task quality, hardware timing or energy
are measured. This prevents a decoder-only gain becoming a pipeline claim.
"""

import argparse
import inspect
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from torch.utils.flop_counter import FlopCounterMode

from activation_pilot import ROOT, digest, revision, write_json
from convolution_geometry import MatrixCounter, attention_counter
from modern_models import SANA
from profile_generative_decoders import MODELS, inventory as decoder_inventory
from report_winograd import write_table


TEXT_LENGTHS = {"wan22-ti2v": 512, "sana-sprint": 300}
TRANSFORMERS = {"wan22-ti2v": "WanTransformer3DModel", "sana-sprint": "SanaTransformer2DModel"}


def denoiser_inventory(model, execute):
    linear, convolutions = [], []

    def capture(name):
        def hook(layer, inputs, output):
            if isinstance(layer, torch.nn.Linear):
                linear.append({"name": name, "input_shape": list(inputs[0].shape),
                               "output_shape": list(output.shape),
                               "macs": output.numel() * layer.in_features})
            else:
                convolutions.append({"name": name, "input_shape": list(inputs[0].shape),
                                     "output_shape": list(output.shape),
                                     "macs": output.numel() * layer.in_channels // layer.groups
                                             * layer.weight.shape[2:].numel()})
        return hook

    handles = [module.register_forward_hook(capture(name)) for name, module in model.named_modules()
               if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.Conv3d))]
    try:
        with MatrixCounter() as matrix, attention_counter(matrix) as attention:
            output = execute()
    finally:
        for handle in handles:
            handle.remove()
    convolution_macs = sum(row["macs"] for row in convolutions)
    total = matrix.macs + attention["macs"] + convolution_macs
    with FlopCounterMode(display=False) as independent:
        other = execute()
    if list(output.shape) != list(other.shape) or independent.get_total_flops() != 2 * total:
        raise ValueError("independent dispatch FLOPs disagree with complete denoiser matrix/conv inventory")
    kv = [row for row in linear if ".attn2.to_k" in row["name"] or ".attn2.to_v" in row["name"]]
    return {"output_shape": list(output.shape), "linear_calls": linear,
            "convolution_calls": convolutions, "explicit_matrix_macs": matrix.macs,
            "sdpa_macs": attention["macs"], "sdpa_calls": attention["calls"],
            "convolution_macs": convolution_macs, "matrix_and_convolution_macs": total,
            "independent_dispatch_flops": independent.get_total_flops(),
            "text_kv_projection_macs": sum(row["macs"] for row in kv),
            "text_kv_output_values_per_branch": sum(torch.Size(row["output_shape"]).numel() for row in kv)}


def scenarios(denoiser_macs, decoder_macs, text_kv_macs, steps, branches):
    if (min(denoiser_macs, decoder_macs) <= 0 or not 0 <= text_kv_macs <= denoiser_macs
            or not steps or not branches or min(*steps, *branches) < 1):
        raise ValueError("positive work/step/branch counts and bounded reusable projection work required")
    rows = []
    for count in steps:
        for guidance in branches:
            denoising = count * guidance * denoiser_macs
            total = denoising + decoder_macs
            cached_work = (count - 1) * guidance * text_kv_macs
            rows.append({"denoising_steps": count, "guidance_branches": guidance,
                         "denoiser_macs": denoising, "decoder_macs": decoder_macs,
                         "denoiser_plus_decoder_macs": total, "decoder_mac_fraction": decoder_macs / total,
                         "ideal_text_kv_reuse_saved_macs": cached_work,
                         "ideal_text_kv_reuse_mac_fraction": cached_work / total,
                         "decoder_mac_fraction_after_ideal_text_kv_reuse": decoder_macs / (total - cached_work)})
    return rows


def cached_configuration(repository, checkpoint, name):
    path = Path(hf_hub_download(repository, name, revision=checkpoint, local_files_only=True))
    return path, json.loads(path.read_text())


@torch.inference_mode()
def profile(name, shape, text_length):
    import diffusers

    vae_class, repository, checkpoint, default_shape, _ = MODELS[name]
    shape = tuple(shape or default_shape)
    if (len(shape) != len(default_shape) or min(shape) < 1 or shape[0] != 1
            or shape[1] != default_shape[1] or text_length < 1):
        raise ValueError("positive single-sample model-compatible latent and text dimensions required")
    transformer_path, configuration = cached_configuration(repository, checkpoint, "transformer/config.json")
    vae_path, vae_configuration = cached_configuration(repository, checkpoint, "vae/config.json")
    transformer_class = getattr(diffusers, TRANSFORMERS[name])
    with torch.device("meta"):
        model = transformer_class.from_config(configuration).eval().requires_grad_(False).to(torch.bfloat16)
        latent = torch.empty(shape, dtype=torch.bfloat16)
        text_dim = configuration["text_dim"] if name == "wan22-ti2v" else configuration["caption_channels"]
        condition = torch.empty(1, text_length, text_dim, dtype=torch.bfloat16)
        arguments = {"hidden_states": latent, "encoder_hidden_states": condition,
                     "timestep": torch.empty(1), "return_dict": False}
        if name == "sana-sprint":
            arguments["guidance"] = torch.empty(1)
        denoiser = denoiser_inventory(model, lambda: model(**arguments)[0])
        parameters = sum(parameter.numel() for parameter in model.parameters())
        vae = getattr(diffusers, vae_class).from_config(vae_configuration).eval().requires_grad_(False).to(torch.bfloat16)
        decoder = decoder_inventory(vae, lambda: vae.decode(latent, return_dict=False)[0])
    return {"model": name, "latent_shape": list(shape), "text_length": text_length,
            "text_tokens": "dense supplied length; prompt-dependent masking/pruning not modeled",
            "checkpoint": {"repository": repository, "revision": checkpoint, "weights_loaded": False,
                           "transformer_config_sha256": digest(transformer_path),
                           "vae_config_sha256": digest(vae_path)},
            "transformer_parameter_elements": parameters, "denoiser": denoiser, "decoder": decoder,
            "installed_transformer_source_sha256": digest(Path(inspect.getfile(transformer_class))),
            "torch": torch.__version__, "diffusers": diffusers.__version__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=TRANSFORMERS, required=True)
    parser.add_argument("--latent-shape", type=int, nargs="+")
    parser.add_argument("--text-length", type=int)
    parser.add_argument("--steps", type=int, nargs="+", default=[2, 4, 8, 16, 32, 50])
    parser.add_argument("--guidance-branches", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    text_length = TEXT_LENGTHS[args.model] if args.text_length is None else args.text_length
    result = profile(args.model, args.latent_shape, text_length)
    denoiser, decoder = result["denoiser"], result["decoder"]
    rows = scenarios(denoiser["matrix_and_convolution_macs"], decoder["matrix_and_convolution_macs"],
                     denoiser["text_kv_projection_macs"], args.steps, args.guidance_branches)
    values = denoiser["text_kv_output_values_per_branch"]
    sources = ("profile_diffusion_scope.py", "profile_generative_decoders.py", "convolution_geometry.py",
               "modern_models.py", "activation_pilot.py")
    result.update(schema=1, kind="diffusion-denoiser-decoder-meta-scope", status="complete",
                  experiments=revision(ROOT), scenarios=rows,
                  text_kv_raw_payload_per_branch={f"bits{bits}": (values * bits + 7) // 8 for bits in (4, 8, 9, 16)},
                  source_sha256={name: digest(ROOT / "scripts" / name) for name in sources},
                  limitations=[
                      "No checkpoint weights or real activations; no quality, timing, physical traffic or energy measured",
                      "Steps/branches are arithmetic scenarios, not validated generation configurations",
                      "Denoiser-plus-decoder denominator excludes text/image encoders, scheduler and non-matrix/vector work",
                      "MAC fractions are not energy fractions, runtime fractions or whole-pipeline speedups",
                      "Text K/V reuse is established prior art and assumes fixed condition/weights over the denoising trajectory",
                      "Cache payload is a raw bit-count lower bound, excluding metadata, alignment and all other live state",
                      "Cache precision/placement and quantized full-output quality are not tested by this shape profile",
                  ])
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "report.json", result)
    write_table(args.output / "scenarios.csv", rows)
    print(json.dumps({"model": args.model, "denoiser_macs_per_call": denoiser["matrix_and_convolution_macs"],
                      "decoder_macs": decoder["matrix_and_convolution_macs"],
                      "text_kv_projection_macs_per_call": denoiser["text_kv_projection_macs"],
                      "text_kv_raw_payload_per_branch": result["text_kv_raw_payload_per_branch"]}))


if __name__ == "__main__":
    main()
