#!/usr/bin/env python3
"""Capture causal SANA-Sprint residual gates and last-FFN projection operands.

Uses a local pinned checkpoint without downloads. Read-only hooks sample actual
rows; a second unhooked trajectory must reproduce native latent bytes. This is
an operand-discovery experiment, not full-image task evaluation.
"""

import argparse
from contextlib import contextmanager
import inspect
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from convolution_regions import same_bits
from modern_models import SANA, provenance

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "A red ceramic teapot on a wooden table, soft daylight, detailed photograph."


PINNED_FILES = {
    "model_index.json": "e3294833370d55fe1d568ab6f9b24df46c4270403d24daffd594eb01927e3fca",
    "scheduler/scheduler_config.json": "9a2c56f902710bfde73c81045c7fb99902ab3ead525fa201b58a35817995173b",
    "text_encoder/config.json": "733f241a6692770dfba10383e2c5a56a4f88b320732d9ee8fa16118737eca84d",
    "text_encoder/model-00001-of-00002.safetensors": "e909230aabafad02d097c7dc02f2ae062b4e6b0593477c1f07679d277e09ce71",
    "text_encoder/model-00002-of-00002.safetensors": "48e14f6b7a917e54cabc4ff2047ac2bfe0dae663e771eed3a8acf4ea27dcac18",
    "text_encoder/model.safetensors.index.json": "92764588f700e36874c52f9f05bba143857e5069fc69b14450f907a1cdf879ed",
    "tokenizer/special_tokens_map.json": "baec30ea10906f16adb8c18af7a34023002c1746542612b8b41c9f09e1351351",
    "tokenizer/tokenizer.json": "5f7eee611703c5ce5d1eee32d9cdcfe465647b8aff0c1dfb3bed7ad7dbb05060",
    "tokenizer/tokenizer.model": "61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2",
    "tokenizer/tokenizer_config.json": "cb32b7929c62608d46572e813112b3ad8a841fb98fdd6a4da8559e368a951c89",
    "transformer/config.json": "9a2d4ea76558c35f8749775dc3eb02820c9af682f1cfbe95c6670702735156cc",
    "transformer/diffusion_pytorch_model.safetensors": "9069dd697395b96a59d1f74837461f7aeb3d95e55b67fa85c9f31c9106b65e87",
    "vae/config.json": "ba6f3d3e44d75d44fdd3760097c069173b5b925e6d14604d5d3582628d09cca6",
    "vae/diffusion_pytorch_model.safetensors": "dfd991d1b54ffabf22745c5885589d8f2a7bc59930d95d92bd741c4fc64454bb",
}


def save(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def host(value):
    return value.detach().float().cpu().numpy()


def row_indices(total, count):
    if total < 1 or count < 1:
        raise ValueError("positive row dimensions required")
    return np.rint(np.linspace(0, total - 1, min(count, total))).astype(np.int64)


@contextmanager
def projection_hooks(blocks, output, report, rows, flush):
    """Restore all hooks even when capture fails; never consume model RNG."""
    contexts = {}
    written = set()
    handles = []

    def block_pre(number):
        def hook(layer, args, kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            timestep = kwargs["timestep"] if "timestep" in kwargs else args[4]
            gate = (
                layer.scale_shift_table[None] + timestep.reshape(hidden.shape[0], 6, -1)
            )[:, 5]
            contexts[number] = {
                "gate": host(gate),
                "gate_dtype": str(gate.dtype),
                "block_input_shape": list(hidden.shape),
            }

        return hook

    def norm_pre(number):
        def hook(layer, args):
            value = args[0]
            matrix = value.reshape(-1, value.shape[-1])
            indices = row_indices(len(matrix), rows)
            state = contexts[number]
            state["indices"] = indices
            state["skip_rows"] = host(
                matrix[torch.from_numpy(indices).to(matrix.device)]
            )

        return hook

    def point_hook(number):
        def hook(layer, args, result):
            state = contexts[number]
            value = args[0]
            matrix = value.permute(0, 2, 3, 1).reshape(-1, value.shape[1])
            projected = result.permute(0, 2, 3, 1).reshape(-1, result.shape[1])
            indices = state["indices"]
            device_indices = torch.from_numpy(indices).to(matrix.device)
            if number not in written:
                weight = host(layer.weight[:, :, 0, 0])
                filename = f"weight{number:02d}.npz"
                np.savez_compressed(output / filename, weight=weight)
                report["weights"].append(
                    {
                        "block": number,
                        "checkpoint_key": f"transformer_blocks.{number}.ff.conv_point.weight",
                        "arrays": filename,
                        "arrays_sha256": digest(output / filename),
                        "weight_identity": array_identity(weight),
                        "dtype": str(layer.weight.dtype),
                    }
                )
                written.add(number)
            filename = f'call{len(report["calls"]):03d}-block{number:02d}.npz'
            arrays = {
                "indices": indices,
                "skip_rows": state["skip_rows"],
                "gate": state["gate"],
                "source_rows": host(matrix[device_indices]),
                "native_projection_rows": host(projected[device_indices]),
            }
            np.savez_compressed(output / filename, **arrays)
            report["calls"].append(
                {
                    "block": number,
                    "input_shape": list(value.shape),
                    "output_shape": list(result.shape),
                    "input_dtype": str(value.dtype),
                    "gate_dtype": state["gate_dtype"],
                    "block_input_shape": state["block_input_shape"],
                    "arrays": filename,
                    "arrays_sha256": digest(output / filename),
                }
            )
            flush()
            print(
                "CAPTURE", len(report["calls"]), number, tuple(matrix.shape), flush=True
            )

        return hook

    try:
        for number, block in enumerate(blocks):
            if block.ff.norm_type is not None or block.ff.residual_connection:
                raise ValueError(
                    "capture expects the final unnormalized projection without an internal residual"
                )
            if (
                block.ff.conv_point.kernel_size != (1, 1)
                or block.ff.conv_point.bias is not None
            ):
                raise ValueError("capture expects a bias-free final1x1 projection")
            handles.extend(
                [
                    block.register_forward_pre_hook(
                        block_pre(number), with_kwargs=True
                    ),
                    block.norm2.register_forward_pre_hook(norm_pre(number)),
                    block.ff.conv_point.register_forward_hook(point_hook(number)),
                ]
            )
        yield
    finally:
        for handle in handles:
            handle.remove()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    default_checkpoint = (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + SANA[0].replace("/", "--"))
        / "snapshots"
        / SANA[1]
    )
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--seed", type=int, default=247019)
    parser.add_argument("--rows", type=int, default=16)
    return parser.parse_args()


@torch.inference_mode()
def main():
    args = arguments()
    if not args.checkpoint.is_dir() or args.rows < 1 or not torch.cuda.is_available():
        raise ValueError("local checkpoint, positive sample count and CUDA required")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("commit experiment source changes before capturing evidence")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "scope": __doc__,
        "script_sha256": digest(Path(__file__)),
        "experiments_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "source_files": {
            name: digest(ROOT / "scripts" / name)
            for name in (
                "sana_projection_capture.py",
                "array_evidence_audit.py",
                "convolution_regions.py",
                "modern_models.py",
            )
        },
        "checkpoint": provenance(*SANA, args.checkpoint),
        "settings": {
            "prompt": args.prompt,
            "seed": args.seed,
            "steps": 2,
            "height": 1024,
            "width": 1024,
            "guidance_scale": 4.5,
            "rows_per_call": args.rows,
            "output_type": "latent",
        },
        "calls": [],
        "weights": [],
    }
    if report["checkpoint"]["files_sha256"] != PINNED_FILES:
        raise ValueError("local checkpoint files differ from the pinned SANA snapshot")
    target = args.output / "report.json"

    def flush():
        save(target, report)

    flush()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    try:
        from diffusers import SanaSprintPipeline

        pipe = SanaSprintPipeline.from_pretrained(
            args.checkpoint, torch_dtype=torch.bfloat16, local_files_only=True
        )
        pipe.set_progress_bar_config(disable=True)
        pipe.enable_model_cpu_offload()
        for model in (pipe.transformer, pipe.vae, pipe.text_encoder):
            model.eval().requires_grad_(False)
        source = Path(inspect.getfile(type(pipe.transformer)))
        shutil.copyfile(source, args.output / "installed_sana_transformer.py")
        report["installed_transformer_sha256"] = digest(source)
        blocks = pipe.transformer.transformer_blocks
        if len(blocks) != pipe.transformer.config.num_layers:
            raise ValueError("executed blocks differ from the loaded configuration")
        report["block_count"] = len(blocks)

        def decode():
            return pipe(
                prompt=args.prompt,
                num_inference_steps=2,
                height=1024,
                width=1024,
                guidance_scale=4.5,
                output_type="latent",
                generator=torch.Generator("cuda").manual_seed(args.seed),
            ).images

        with projection_hooks(blocks, args.output, report, args.rows, flush):
            captured = decode().float().cpu()
        np.savez_compressed(args.output / "latent.npz", latent=captured.numpy())
        report["latent_arrays_sha256"] = digest(args.output / "latent.npz")
        flush()
        repeat = decode().float().cpu()
        np.savez_compressed(args.output / "repeat-latent.npz", latent=repeat.numpy())
        report["repeat_latent_sha256"] = digest(args.output / "repeat-latent.npz")
        report["read_only_capture_matches_native_bytes"] = same_bits(captured, repeat)
        if not report["read_only_capture_matches_native_bytes"]:
            raise ValueError(
                "read-only projection capture changed final native latent bytes"
            )
        if len(report["calls"]) != 2 * len(blocks) or len(report["weights"]) != len(
            blocks
        ):
            raise ValueError(
                "capture differs from configured blocks by two native denoising calls"
            )
        report["status"] = "complete"
        flush()
        print("COMPLETE", len(report["calls"]), flush=True)
    except Exception as error:
        report.update(
            status="failed",
            failure={"type": type(error).__name__, "message": str(error)},
        )
        flush()
        raise


if __name__ == "__main__":
    main()
