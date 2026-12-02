"""Native50-step LTX trajectory with sparse last-projection operand capture.

Uses only cached pinned weights and precomputed native positive/negative prompt
embeddings. Sequential CPU offload makes13B weights fit the research machine;
it is not target performance. No quantized complete-generator result is claimed.
"""

from datetime import datetime, timezone
import inspect
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).parent
EXPERIMENTS = ROOT.parents[1] / "code/tensor-inference-experiments"
sys.path.insert(0, str(EXPERIMENTS / "scripts"))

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


@torch.inference_mode()
def main():
    out = ROOT / "ltx-native-main-projections-20261202"
    out.mkdir(exist_ok=False)
    checkpoint = (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + REPOSITORY.replace("/", "--"))
        / "snapshots"
        / REVISION
    )
    prompt_root = ROOT / "ltx-cached-native-prompt-20261202"
    prompt_report = json.loads((prompt_root / "report.json").read_text())
    assert (
        prompt_report["status"] == "complete"
        and prompt_report["native_repeat_matches_bytes"]
    )
    assert (
        digest(prompt_root / prompt_report["arrays"]) == prompt_report["arrays_sha256"]
    )
    selected_steps = (0, 24, 49)
    report = {
        "status": "running",
        "scope": __doc__,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": digest(Path(__file__)),
        "repository": REPOSITORY,
        "revision": REVISION,
        "prompt_report_sha256": digest(prompt_root / "report.json"),
        "settings": {
            "frames": 9,
            "height": 256,
            "width": 256,
            "steps": 50,
            "guidance_scale": 3.0,
            "seed": 247019,
            "selected_steps": selected_steps,
            "rows_per_projection": 4,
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
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(target)

    save()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    handles = []
    try:
        for folder in ("transformer", "vae", "scheduler"):
            for path in sorted((checkpoint / folder).iterdir()):
                if path.is_file():
                    relative = str(path.relative_to(checkpoint))
                    report["checkpoint_files_sha256"][relative] = digest(path)
                    save()
                    print("HASHED", relative, flush=True)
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
                    np.linspace(0, len(matrix) - 1, min(4, len(matrix)))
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
                height=256,
                width=256,
                num_frames=9,
                num_inference_steps=50,
                guidance_scale=3.0,
                output_type="latent",
                generator=torch.Generator("cuda").manual_seed(247019),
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
            and len(report["capture_steps"]) == len(report["repeat_steps"]) == 50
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


if __name__ == "__main__":
    main()
