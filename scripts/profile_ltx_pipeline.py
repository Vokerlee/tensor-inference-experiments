#!/usr/bin/env python3
"""Local config-only LTX component and complete-request matrix-work profiles.

No numerical weights, downloads or GPU execution. Request assumptions are
explicit, and dense matrix/convolution MACs do not establish energy shares.
"""

import argparse
import ast
from importlib.metadata import version
import inspect
import json
from math import prod
from pathlib import Path
import shutil
import subprocess

import torch

from array_evidence_audit import digest
from modern_model_geometry import matrix_interface
from profile_generative_decoders import inventory


ROOT = Path(__file__).resolve().parents[1]
REVISION = "2101082f5eb5540770a2df43747feadb6f69b889"
CONFIGS = {
    "vae/config.json": "122ae7eafa88fe5c865fe48578bfc06c9330806c2cf75dc44d75a96877c4a746",
    "transformer/config.json": "3a0ed8f28c6e30f9ed1ededc56be5f17322d11baa2b27e16bff1e2bad8a94f6e",
    "text_encoder/config.json": "0508e45316ecdc8ec6b8adf70f6de038f7ec7c68b14ddbb823d1ee864a542c38",
}
DEFAULT_SHAPES = ((9, 128, 128), (9, 256, 256), (161, 512, 704))


def numerical_sources():
    """Fingerprint local module imports, without importing optional runtime paths."""
    sources, pending = {}, [Path(__file__).name]
    while pending:
        name = pending.pop()
        if name in sources:
            continue
        path = ROOT / "scripts" / name
        sources[name] = digest(path)
        for node in ast.parse(path.read_text()).body:
            modules = (
                [node.module]
                if isinstance(node, ast.ImportFrom) and node.module
                else (
                    [item.name for item in node.names]
                    if isinstance(node, ast.Import)
                    else []
                )
            )
            for module in modules:
                local = module.split(".")[0] + ".py"
                if (ROOT / "scripts" / local).is_file() and local not in sources:
                    pending.append(local)
    return dict(sorted(sources.items()))


def component(model, execute):
    """Observe projections once, despite the separate dispatch-count replay."""
    if any(parameter.device.type != "meta" for parameter in model.parameters()):
        raise ValueError("shape profiling requires exclusively meta parameters")
    projections = []
    observe = True

    def hook(name):
        def capture(layer, arguments, output):
            if observe:
                rows = prod(output.shape[:-1])
                projections.append(
                    dict(
                        name=name,
                        M=rows,
                        K=layer.in_features,
                        N=layer.out_features,
                        macs=rows * layer.in_features * layer.out_features,
                        interface=matrix_interface(
                            rows, layer.in_features, layer.out_features
                        ),
                    )
                )

        return capture

    def run():
        nonlocal observe
        output = execute()
        observe = False
        return output

    handles = [
        layer.register_forward_hook(hook(name))
        for name, layer in model.named_modules()
        if isinstance(layer, torch.nn.Linear)
    ]
    try:
        geometry = inventory(model, run)
    finally:
        for handle in handles:
            handle.remove()
    if sum(row["macs"] for row in projections) > geometry["explicit_matrix_macs"]:
        raise ValueError(
            "linear module work exceeds independently dispatched matrix work"
        )
    return dict(
        geometry=geometry,
        linear_projections=projections,
        parameter_elements_model=sum(p.numel() for p in model.parameters()),
        parameter_storage_bytes_if_bf16=sum(p.numel() * 2 for p in model.parameters()),
    )


def save(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def settings(args):
    shapes = args.shapes or [list(shape) for shape in DEFAULT_SHAPES]
    if (
        not shapes
        or len({tuple(shape) for shape in shapes}) != len(shapes)
        or any(
            len(shape) != 3
            or min(shape) < 1
            or shape[0] % 8 != 1
            or shape[1] % 32
            or shape[2] % 32
            for shape in shapes
        )
        or not args.steps
        or min(args.steps) < 1
        or len(set(args.steps)) != len(args.steps)
        or not args.guidance_batches
        or len(set(args.guidance_batches)) != len(args.guidance_batches)
        or args.prompt_tokens < 1
        or not 0 < args.frame_rate < float("inf")
    ):
        raise ValueError(
            "unique 8n+1/multiple32 shapes and positive request assumptions required"
        )
    for name, sha in CONFIGS.items():
        if digest(args.checkpoint / name) != sha:
            raise ValueError(
                "local configuration differs from the pinned LTX checkpoint"
            )
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("clean committed profiling sources required")
    return shapes


@torch.inference_mode()
def profile(args):
    shapes = settings(args)
    from diffusers import AutoencoderKLLTXVideo, LTXPipeline, LTXVideoTransformer3DModel
    from transformers import T5Config, T5EncoderModel

    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    configuration = {}
    for name in CONFIGS:
        target = args.output / "configuration" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.checkpoint / name, target)
        configuration[name] = json.loads(target.read_text())
    installed = {}
    for name, factory in (
        ("vae", AutoencoderKLLTXVideo),
        ("transformer", LTXVideoTransformer3DModel),
        ("pipeline", LTXPipeline),
        ("text_encoder", T5EncoderModel),
    ):
        source = Path(inspect.getfile(factory))
        target = args.output / "installed-sources" / source.name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, target)
        installed[name] = dict(
            file=str(target.relative_to(args.output)), sha256=digest(target)
        )
    signature = inspect.signature(LTXPipeline.__call__)
    report = dict(
        schema=1,
        kind="ltx-complete-request-work",
        status="running",
        experiments=dict(
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            dirty=False,
        ),
        source_sha256=numerical_sources(),
        software={
            name: version(name)
            for name in ("torch", "numpy", "diffusers", "transformers")
        },
        checkpoint=dict(
            repository="Lightricks/LTX-Video-0.9.7-dev",
            revision=REVISION,
            config_sha256=CONFIGS,
            weights_loaded=False,
        ),
        installed_sources=installed,
        pipeline_defaults={
            name: signature.parameters[name].default
            for name in (
                "height",
                "width",
                "num_frames",
                "frame_rate",
                "num_inference_steps",
                "guidance_scale",
                "max_sequence_length",
            )
        },
        settings=dict(
            shapes=shapes,
            steps=args.steps,
            guidance_batches=args.guidance_batches,
            prompt_tokens=args.prompt_tokens,
            frame_rate=args.frame_rate,
            dtype="BF16 meta",
            batch=1,
        ),
        scopes=[],
        limitations=[
            "Dense matrix/convolution mathematical work, not target energy, latency or memory transfers",
            "All parameters are meta; no numerical weights or GPU/model-value execution",
            "Embedding lookup, vector/nonlinear operations, scheduler and tokenization are excluded",
            "Masked attention is counted densely; no sparse-kernel work elision is established",
            "Only the VAE decoder is executed; its instantiated model parameter count also includes unused encoder parameters",
            "Hypothetical BF16 parameter bytes are not compulsory reads or simultaneous target residency",
            "Cached prompt scenarios skip only text encoding, not denoiser cross-attention projections",
            "Step/guidance variants are shape scenarios, not validated distilled models or quality claims",
            "BF16/FP8 interface capacities are geometry, not physical transfers or a validated quantization choice",
        ],
    )
    path = args.output / "report.json"
    save(path, report)
    try:
        with torch.device("meta"):
            text_config = T5Config.from_dict(configuration["text_encoder/config.json"])
            text_config._attn_implementation = "eager"
            text = (
                T5EncoderModel(text_config)
                .eval()
                .requires_grad_(False)
                .to(dtype=torch.bfloat16)
            )
            ids = torch.ones(1, args.prompt_tokens, dtype=torch.long)
            mask = torch.ones_like(ids)
            report["text_encoder_one_prompt"] = component(
                text,
                lambda: text(input_ids=ids, attention_mask=mask, return_dict=False)[0],
            )
            save(path, report)
            del text
            vae = (
                AutoencoderKLLTXVideo.from_config(configuration["vae/config.json"])
                .eval()
                .requires_grad_(False)
                .to(dtype=torch.bfloat16)
            )
            denoiser = (
                LTXVideoTransformer3DModel.from_config(
                    configuration["transformer/config.json"]
                )
                .eval()
                .requires_grad_(False)
                .to(dtype=torch.bfloat16)
            )
            if (vae.spatial_compression_ratio, vae.temporal_compression_ratio) != (
                32,
                8,
            ):
                raise ValueError("pinned latent compression contract changed")
            for frames, height, width in shapes:
                shape = (1, 128, (frames - 1) // 8 + 1, height // 32, width // 32)
                latent = torch.empty(shape, dtype=torch.bfloat16)
                decoder = component(
                    vae,
                    lambda: vae.decode(latent, temb=torch.zeros(1), return_dict=False)[
                        0
                    ],
                )
                if decoder["geometry"]["output_shape"] != [1, 3, frames, height, width]:
                    raise ValueError(
                        "executed decoder output differs from request geometry"
                    )
                for batch in args.guidance_batches:
                    packed = torch.empty(
                        batch, prod(shape[2:]), 128, dtype=torch.bfloat16
                    )
                    prompt = torch.empty(
                        batch, args.prompt_tokens, 4096, dtype=torch.bfloat16
                    )
                    timestep = torch.ones(batch)
                    attention_mask = torch.ones(batch, args.prompt_tokens)
                    work = component(
                        denoiser,
                        lambda: denoiser(
                            packed,
                            prompt,
                            timestep,
                            attention_mask,
                            num_frames=shape[2],
                            height=shape[3],
                            width=shape[4],
                            rope_interpolation_scale=(8 / args.frame_rate, 32, 32),
                            return_dict=False,
                        )[0],
                    )
                    row = dict(
                        frames=frames,
                        height=height,
                        width=width,
                        latent_shape=list(shape),
                        denoiser_guidance_batch=batch,
                        text_prompt_calls=batch,
                        decoder=decoder,
                        denoiser_one_call=work,
                        step_cases=[],
                    )
                    decode_macs = decoder["geometry"]["matrix_and_convolution_macs"]
                    denoise_macs = work["geometry"]["matrix_and_convolution_macs"]
                    text_macs = report["text_encoder_one_prompt"]["geometry"][
                        "matrix_and_convolution_macs"
                    ]
                    for steps in args.steps:
                        cold = decode_macs + steps * denoise_macs + batch * text_macs
                        cached = decode_macs + steps * denoise_macs
                        row["step_cases"].append(
                            dict(
                                steps=steps,
                                cold_prompt_request_macs=cold,
                                cached_prompt_request_macs=cached,
                                decoder_mac_fraction=decode_macs / cold,
                                decoder_mac_fraction_cached=decode_macs / cached,
                            )
                        )
                    report["scopes"].append(row)
                    save(path, report)
                    print(
                        "PASS",
                        frames,
                        height,
                        width,
                        "guidance batch",
                        batch,
                        flush=True,
                    )
        report["status"] = "complete"
        save(path, report)
    except Exception as error:
        report.update(
            status="failed", failure=dict(type=type(error).__name__, message=str(error))
        )
        save(path, report)
        raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--shape",
        dest="shapes",
        nargs=3,
        type=int,
        action="append",
        metavar=("FRAMES", "HEIGHT", "WIDTH"),
    )
    parser.add_argument("--steps", nargs="+", type=int, default=[1, 2, 4, 8, 50])
    parser.add_argument(
        "--guidance-batches", nargs="+", type=int, choices=(1, 2), default=[1, 2]
    )
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--frame-rate", type=float, default=25)
    parser.add_argument("--output", type=Path, required=True)
    profile(parser.parse_args())


if __name__ == "__main__":
    main()
