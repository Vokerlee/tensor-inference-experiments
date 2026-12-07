"""Capture consecutive native LTX operands with only one block resident.

Re-enter an already recorded denoising step at its exact saved input (or the
native seeded initial latent). All old sampled anchors must match bit for bit.
No text encoder, decoder, new checkpoint or full trajectory is loaded.
"""

import argparse
import inspect
import json
from pathlib import Path

from accelerate import init_empty_weights
from diffusers import LTXPipeline, LTXVideoTransformer3DModel
import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import complete_report, local_checkpoint, save_report, source_provenance
from ltx_decoder_capture import REPOSITORY, REVISION
from stream_checkpoint_block import BlockLoader

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "stream_checkpoint_block.py",
    "experiment_evidence.py",
    "array_evidence_audit.py",
    "ltx_decoder_capture.py",
)


class CaptureFinished(Exception):
    """Stop before the last requested FFN output projection is executed."""


def verify_anchors(source, indices, recorded):
    matrix = source.reshape(-1, source.shape[-1])
    if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= len(matrix)):
        raise ValueError("sample indices escape the full native operand")
    selected = matrix[torch.from_numpy(indices).to(matrix.device)].float().cpu().numpy()
    if (
        selected.dtype != recorded.dtype
        or selected.shape != recorded.shape
        or selected.tobytes() != recorded.tobytes()
    ):
        raise ValueError("consecutive capture differs from recorded native anchors")
    return array_identity(selected)


@torch.inference_mode()
def capture(args):
    provenance = source_provenance(ROOT, SOURCES)
    parent = complete_report(args.parent)
    settings = parent["settings"]
    if parent["revision"] != REVISION or settings["guidance_scale"] <= 1:
        raise ValueError("matching pinned native classifier-free-guidance capture required")
    if not set(args.steps) <= set(settings["selected_steps"]):
        raise ValueError("every selected step needs existing sampled anchors")
    prompt_parent = complete_report(args.prompt)
    if digest(args.prompt / "report.json") != parent["prompt_report_sha256"]:
        raise ValueError("native prompt provenance differs")
    if digest(args.prompt / prompt_parent["arrays"]) != prompt_parent["arrays_sha256"]:
        raise ValueError("native prompt tensor archive changed")
    checkpoint = local_checkpoint(REPOSITORY, REVISION, args.checkpoint)
    for label, cls in (("pipeline", LTXPipeline), ("transformer", LTXVideoTransformer3DModel)):
        if digest(Path(inspect.getfile(cls))) != parent[f"installed_{label}_sha256"]:
            raise ValueError(f"installed native {label} differs from original capture")
    config = json.loads((checkpoint / "transformer/config.json").read_text())
    if min(args.blocks) < 0 or max(args.blocks) >= config["num_layers"]:
        raise ValueError("requested block is outside the native model")
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running", scope=__doc__, **provenance,
        repository=REPOSITORY, revision=REVISION,
        parent_report_sha256=digest(args.parent / "report.json"),
        settings=dict(**settings, consecutive_steps=args.steps, consecutive_blocks=args.blocks),
        installed_pipeline_sha256=parent["installed_pipeline_sha256"],
        installed_transformer_sha256=parent["installed_transformer_sha256"],
        calls=[], checkpoint_files_sha256={},
        limitations=["Original short native clip and prompt only; no task accuracy or target-chip timing claim."],
    )
    target = args.output / "report.json"
    save_report(target, report)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.cuda.set_per_process_memory_fraction(0.5)
    with init_empty_weights():
        model = LTXVideoTransformer3DModel.from_config(config)
    model.to(dtype=torch.bfloat16).eval().requires_grad_(False)
    loader = BlockLoader(checkpoint / "transformer")
    handles = []
    current = {}
    try:
        # Hash existing used shards against the original capture before execution.
        index = loader.index
        keys = [name for name, _ in model.named_parameters() if not name.startswith("transformer_blocks.")]
        keys += [name for name in index if any(name.startswith(f"transformer_blocks.{b}.") for b in range(max(args.blocks) + 1))]
        files = {"transformer/config.json", "transformer/diffusion_pytorch_model.safetensors.index.json"}
        files.update("transformer/" + index[name] for name in keys)
        for name in sorted(files):
            checksum = digest(checkpoint / name)
            if checksum != parent["checkpoint_files_sha256"][name]:
                raise ValueError(f"pinned local checkpoint changed: {name}")
            report["checkpoint_files_sha256"][name] = checksum
        loader.load(model, skip=tuple(name for name, _ in model.named_parameters() if name.startswith("transformer_blocks.")))
        pipe = LTXPipeline(scheduler=None, vae=None, text_encoder=None, tokenizer=None, transformer=model)
        with np.load(args.prompt / prompt_parent["arrays"]) as data:
            embeddings = torch.cat([torch.from_numpy(data[key]) for key in ("negative_prompt_embeds", "prompt_embeds")]).to("cuda", torch.bfloat16)
            mask = torch.cat([torch.from_numpy(data[key]) for key in ("negative_prompt_attention_mask", "prompt_attention_mask")]).to("cuda", torch.bool)

        def pre_block(number):
            def hook(module, inputs):
                skip = ("ff.net.2.weight", "ff.net.2.bias") if number == max(args.blocks) else ()
                loader.load(module, f"transformer_blocks.{number}.", skip=skip)
            return hook

        def operand_hook(number, operation):
            def hook(module, inputs):
                source = inputs[0]
                original = next(row for row in parent["calls"] if row["step"] == current["step"] and row["block"] == number and row["operation"] == operation)
                if list(source.shape) != original["input_shape"] or source.dtype != torch.bfloat16:
                    raise ValueError("native operand geometry or dtype differs")
                original_path = args.parent / original["arrays"]
                if digest(original_path) != original["arrays_sha256"]:
                    raise ValueError("original anchor tensor archive changed")
                with np.load(original_path) as data:
                    anchor_identity = verify_anchors(source, data["indices"], data["source_rows"])
                bits = source.detach().contiguous().view(torch.uint16).cpu().numpy()
                filename = f'step{current["step"]:02d}-block{number:02d}-{operation}.npz'
                np.savez_compressed(args.output / filename, bf16_bits=bits)
                report["calls"].append(dict(
                    step=current["step"], block=number, operation=operation,
                    input_shape=list(source.shape), checkpoint_key=original["checkpoint_key"],
                    arrays=filename, arrays_sha256=digest(args.output / filename),
                    bf16_bits_identity=array_identity(bits), anchor_identity=anchor_identity,
                    original_call_arrays=original["arrays"], anchors_match_bytes=True,
                    batch_boundaries=[0, source.shape[1], 2 * source.shape[1]],
                ))
                save_report(target, report)
                print("CAPTURE", current["step"], number, operation, list(source.shape), flush=True)
                if number == max(args.blocks) and operation == "ffn_last":
                    raise CaptureFinished
            return hook

        for number, block in enumerate(model.transformer_blocks):
            if number > max(args.blocks):
                break
            handles.append(block.register_forward_pre_hook(pre_block(number)))
            handles.append(block.register_forward_hook(lambda module, inputs, output: loader.release(module)))
            if number in args.blocks:
                handles.append(block.attn1.to_out[0].register_forward_pre_hook(operand_hook(number, "self_attention_out")))
                handles.append(block.ff.net[2].register_forward_pre_hook(operand_hook(number, "ffn_last")))
        for step in args.steps:
            current["step"] = step
            if step == 0:
                latent = pipe.prepare_latents(
                    1, config["in_channels"], settings["height"], settings["width"], settings["frames"],
                    torch.float32, "cuda", torch.Generator("cuda").manual_seed(settings["seed"]),
                )
            else:
                previous = next(row for row in parent["capture_steps"] if row["step"] == step - 1)
                path = args.parent / previous["arrays"]
                if digest(path) != previous["arrays_sha256"]:
                    raise ValueError("saved previous-step latent changed")
                with np.load(path) as data:
                    if array_identity(data["latent"]) != previous["latent_identity"]:
                        raise ValueError("previous-step latent identity differs")
                    latent = torch.from_numpy(data["latent"]).to("cuda")
            timestep = next(row["timestep"] for row in parent["capture_steps"] if row["step"] == step)
            try:
                with model.cache_context("cond_uncond"):
                    model(
                        hidden_states=torch.cat([latent] * 2).to(torch.bfloat16),
                        encoder_hidden_states=embeddings,
                        timestep=torch.tensor(timestep, device="cuda", dtype=torch.float32).expand(2),
                        encoder_attention_mask=mask,
                        num_frames=(settings["frames"] - 1) // 8 + 1,
                        height=settings["height"] // 32, width=settings["width"] // 32,
                        rope_interpolation_scale=(8 / 25, 32, 32), return_dict=False,
                    )
            except CaptureFinished:
                pass
            else:
                raise RuntimeError("last requested projection did not stop execution")
            # An intentional early exit skips the last block's post-hook.
            loader.release(model.transformer_blocks[max(args.blocks)])
        if len(report["calls"]) != 2 * len(args.steps) * len(args.blocks):
            raise ValueError("consecutive source capture is incomplete")
        report["status"] = "complete"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        for handle in handles:
            handle.remove()
        loader.close()
        report.update(
            tensor_sha256=loader.tensor_hashes,
            peak_resident_parameter_bytes=loader.peak_resident_parameter_bytes,
            total_loaded_parameter_bytes=loader.loaded_bytes,
            gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        save_report(target, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--prompt", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", nargs="+", type=int, default=[0, 49])
    parser.add_argument("--blocks", nargs="+", type=int, default=[0])
    args = parser.parse_args()
    if len(set(args.steps)) != len(args.steps) or len(set(args.blocks)) != len(args.blocks):
        parser.error("steps and blocks must be unique")
    capture(args)


if __name__ == "__main__":
    main()
