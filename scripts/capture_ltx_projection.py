#!/usr/bin/env python3
"""Native50-step LTX trajectory with sparse last-projection operand capture.

Uses only cached pinned weights and precomputed native positive/negative prompt
embeddings. Sequential CPU offload makes13B weights fit the research machine;
it is not target performance. No quantized complete-generator result is claimed.
"""

import argparse
from datetime import datetime, timezone
import inspect
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from diffusers import (
    AutoencoderKLLTXVideo,
    FlowMatchEulerDiscreteScheduler,
    LTXPipeline,
    LTXVideoTransformer3DModel,
)
from array_evidence_audit import digest, array_identity
from convolution_regions import same_bits
from ltx_decoder_capture import REPOSITORY, REVISION
from experiment_evidence import (
    checkpoint_hashes,
    complete_report,
    local_checkpoint,
    save_report,
    source_provenance,
)

ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def capture(args):
    provenance = source_provenance(
        ROOT,
        (
            "capture_ltx_projection.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
            "convolution_regions.py",
            "ltx_decoder_capture.py",
            "video_input.py",
        ),
    )
    checkpoint = local_checkpoint(REPOSITORY, REVISION, args.checkpoint)
    prompt_root = args.prompt
    prompt_report = complete_report(prompt_root)
    if (
        not prompt_report["native_repeat_matches_bytes"]
        or digest(prompt_root / prompt_report["arrays"])
        != prompt_report["arrays_sha256"]
    ):
        raise ValueError(
            "a byte-repeated native prompt with unchanged tensors is required"
        )
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    selected_steps = args.capture_steps
    requested_rows = args.rows_per_projection
    report = {
        "status": "running",
        "scope": __doc__,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": digest(Path(__file__)),
        **provenance,
        "repository": REPOSITORY,
        "revision": REVISION,
        "prompt_report_sha256": digest(prompt_root / "report.json"),
        "settings": {
            "frames": args.frames,
            "height": args.height,
            "width": args.width,
            "steps": args.steps,
            "guidance_scale": args.guidance_scale,
            "seed": args.seed,
            "selected_steps": selected_steps,
            "rows_per_projection": args.rows_per_projection,
            "output_type": "latent",
            "dtype": "torch.bfloat16",
        },
        "checkpoint_files_sha256": {},
        "calls": [],
        "weights": [],
        "capture_steps": [],
        "repeat_steps": [],
        "phase": "hashing_local_transformer",
    }
    target = out / "report.json"

    def save():
        save_report(target, report)

    save()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    handles = []
    try:
        report["checkpoint_files_sha256"] = checkpoint_hashes(
            checkpoint, ("transformer", "vae", "scheduler")
        )
        save()
        report["phase"] = "loading_native_models"
        save()
        transformer = (
            LTXVideoTransformer3DModel.from_pretrained(
                checkpoint / "transformer",
                torch_dtype=torch.bfloat16,
                local_files_only=True,
                low_cpu_mem_usage=True,
            )
            .eval()
            .requires_grad_(False)
        )
        vae = (
            AutoencoderKLLTXVideo.from_pretrained(
                checkpoint / "vae",
                torch_dtype=torch.bfloat16,
                local_files_only=True,
                low_cpu_mem_usage=True,
            )
            .eval()
            .requires_grad_(False)
        )
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            checkpoint / "scheduler", local_files_only=True
        )
        pipe = LTXPipeline(
            scheduler=scheduler,
            vae=vae,
            text_encoder=None,
            tokenizer=None,
            transformer=transformer,
        )
        pipe.set_progress_bar_config(disable=True)
        pipe.enable_sequential_cpu_offload(gpu_id=0)
        for label, model in [("pipeline", pipe), ("transformer", transformer)]:
            path = Path(inspect.getfile(type(model)))
            shutil.copyfile(path, out / f"installed_{label}.py")
            report[f"installed_{label}_sha256"] = digest(path)
        with np.load(prompt_root / prompt_report["arrays"]) as z:
            prompt = {
                key: torch.from_numpy(z[key]).to(
                    "cuda", dtype=torch.bool if "mask" in key else torch.bfloat16
                )
                for key in (
                    "prompt_embeds",
                    "negative_prompt_embeds",
                    "prompt_attention_mask",
                    "negative_prompt_attention_mask",
                )
            }
        blocks = transformer.transformer_blocks
        assert len(blocks) == transformer.config.num_layers
        report["block_count"] = len(blocks)
        current = {"step": 0, "phase": "capture"}
        contexts = {}
        written = set()

        def active():
            return current["phase"] == "capture" and current["step"] in selected_steps

        def host(value):
            return value.detach().float().cpu().numpy()

        def block_pre(number):
            def hook(layer, args, kwargs):
                if not active():
                    return
                hidden = args[0] if args else kwargs["hidden_states"]
                temb = kwargs["temb"] if "temb" in kwargs else args[2]
                matrix = hidden.reshape(-1, hidden.shape[-1])
                indices = np.rint(
                    np.linspace(
                    0, len(matrix) - 1, min(requested_rows, len(matrix))
                    )
                ).astype(np.int64)
                contexts[number] = {
                    "temb": temb,
                    "shape": list(hidden.shape),
                    "indices": indices,
                    "self_skip": host(
                        matrix[torch.from_numpy(indices).to(matrix.device)]
                    ),
                }

            return hook

        def norm_pre(number):
            def hook(layer, args):
                if not active():
                    return
                state = contexts[number]
                value = args[0]
                matrix = value.reshape(-1, value.shape[-1])
                state["ffn_skip"] = host(
                    matrix[torch.from_numpy(state["indices"]).to(matrix.device)]
                )

            return hook

        def projection_hook(number, operation, block):
            def hook(layer, args, result):
                if not active():
                    return
                state = contexts[number]
                source = args[0]
                matrix = source.reshape(-1, source.shape[-1])
                output = result.reshape(-1, result.shape[-1])
                indices = state["indices"]
                take = torch.from_numpy(indices).to(matrix.device)
                if block.scale_shift_table.device.type == "meta":
                    raise ValueError(
                        "parent residual gates were offloaded before their consuming projection"
                    )
                temb = state["temb"]
                batch, tokens, width = state["shape"]
                modulation = block.scale_shift_table[None, None].to(
                    temb.device
                ) + temb.reshape(batch, temb.size(1), 6, -1)
                gate = modulation[:, :, 2 if operation == "self_attention_out" else 5]
                if gate.shape[1] == 1:
                    gate = gate.expand(batch, tokens, width)
                if tuple(gate.shape) != (batch, tokens, width):
                    raise ValueError("unsupported native per-token gate shape")
                gate_rows = gate.reshape(-1, width)[take]
                key = (number, operation)
                weight_key = f"transformer_blocks.{number}." + (
                    "attn1.to_out.0.weight"
                    if operation == "self_attention_out"
                    else "ff.net.2.weight"
                )
                if key not in written:
                    report["weights"].append(
                        {
                            "block": number,
                            "operation": operation,
                            "checkpoint_key": weight_key,
                            "shape": list(layer.weight.shape),
                            "dtype": str(layer.weight.dtype),
                            "bias_key": (
                                weight_key.removesuffix("weight") + "bias"
                                if layer.bias is not None
                                else None
                            ),
                        }
                    )
                    written.add(key)
                filename = f'call{len(report["calls"]):04d}-step{current["step"]:02d}-block{number:02d}-{operation}.npz'
                arrays = {
                    "indices": indices,
                    "source_rows": host(matrix[take]),
                    "skip_rows": state[
                        "self_skip" if operation == "self_attention_out" else "ffn_skip"
                    ],
                    "gate_rows": host(gate_rows),
                    "native_projection_rows": host(output[take]),
                }
                np.savez_compressed(out / filename, **arrays)
                report["calls"].append(
                    {
                        "step": current["step"],
                        "block": number,
                        "operation": operation,
                        "input_shape": list(source.shape),
                        "output_shape": list(result.shape),
                        "arrays": filename,
                        "arrays_sha256": digest(out / filename),
                        "source_dtype": str(source.dtype),
                        "gate_dtype": str(gate.dtype),
                        "checkpoint_key": weight_key,
                    }
                )
                save()
                print(
                    "CAPTURE",
                    len(report["calls"]),
                    current["step"],
                    number,
                    operation,
                    tuple(matrix.shape),
                    flush=True,
                )

            return hook

        for number, block in enumerate(blocks):
            handles.extend(
                [
                    block.register_forward_pre_hook(
                        block_pre(number), with_kwargs=True
                    ),
                    block.norm2.register_forward_pre_hook(norm_pre(number)),
                    block.attn1.to_out[0].register_forward_hook(
                        projection_hook(number, "self_attention_out", block)
                    ),
                    block.ff.net[2].register_forward_hook(
                        projection_hook(number, "ffn_last", block)
                    ),
                ]
            )

        def callback(pipeline, step, timestep, values):
            assert current["step"] == step
            raw = values["latents"].detach().float().cpu().numpy()
            filename = f'{current["phase"]}-step{step:02d}.npz'
            np.savez_compressed(out / filename, latent=raw)
            entry = {
                "step": step,
                "timestep": float(timestep.cpu()),
                "arrays": filename,
                "arrays_sha256": digest(out / filename),
                "latent_identity": array_identity(raw),
            }
            if current["phase"] == "repeat":
                with np.load(out / f"capture-step{step:02d}.npz") as original:
                    assert (
                        original["latent"].dtype == raw.dtype
                        and original["latent"].shape == raw.shape
                        and original["latent"].tobytes() == raw.tobytes()
                    ), "native trajectory repeat bytes differ"
            report[current["phase"] + "_steps"].append(entry)
            current["step"] = step + 1
            save()
            print("STEP", current["phase"], step, flush=True)
            return values

        def execute():
            return pipe(
                **prompt,
                height=args.height,
                width=args.width,
                num_frames=args.frames,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance_scale,
                output_type="latent",
                generator=torch.Generator("cuda").manual_seed(args.seed),
                callback_on_step_end=callback,
                callback_on_step_end_tensor_inputs=["latents"],
            ).frames

        report["phase"] = "capturing_native_trajectory"
        save()
        try:
            captured = execute().float().cpu()
        finally:
            for handle in handles:
                handle.remove()
            handles.clear()
            contexts.clear()
        np.savez_compressed(out / "final-latent.npz", latent=captured.numpy())
        report["final_latent_sha256"] = digest(out / "final-latent.npz")
        current.update(step=0, phase="repeat")
        report["phase"] = "native_repeat"
        save()
        repeat = execute().float().cpu()
        np.savez_compressed(out / "repeat-final-latent.npz", latent=repeat.numpy())
        report["repeat_final_latent_sha256"] = digest(out / "repeat-final-latent.npz")
        report["native_repeat_matches_bytes"] = same_bits(captured, repeat)
        assert (
            report["native_repeat_matches_bytes"]
            and len(report["capture_steps"])
            == len(report["repeat_steps"])
            == args.steps
        )
        assert (
            len(report["calls"]) == len(selected_steps) * len(blocks) * 2
            and len(report["weights"]) == len(blocks) * 2
        )
        report.update(
            status="complete",
            phase="complete",
            completed_utc=datetime.now(timezone.utc).isoformat(),
        )
        save()
        print("COMPLETE", len(report["calls"]), flush=True)
    except Exception as error:
        for handle in handles:
            handle.remove()
        report.update(
            status="failed",
            failure={"type": type(error).__name__, "message": str(error)},
        )
        save()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=9)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=247019)
    parser.add_argument("--capture-steps", nargs="+", type=int)
    parser.add_argument("--rows-per-projection", type=int, default=4)
    args = parser.parse_args()
    if (
        min(args.frames, args.height, args.width, args.steps, args.rows_per_projection)
        < 1
        or args.frames % 8 != 1
        or args.height % 32
        or args.width % 32
        or not np.isfinite(args.guidance_scale)
        or args.guidance_scale < 1
        or args.seed < 0
    ):
        parser.error(
            "positive geometry, 8n+1 frames, spatial multiples of32, CFG>=1 and nonnegative seed required"
        )
    if args.capture_steps is None:
        args.capture_steps = sorted({0, (args.steps - 1) // 2, args.steps - 1})
    if len(set(args.capture_steps)) != len(args.capture_steps) or any(
        not 0 <= step < args.steps for step in args.capture_steps
    ):
        parser.error("distinct capture steps must fall within the denoising trajectory")
    capture(args)


if __name__ == "__main__":
    main()
