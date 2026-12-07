"""Verify one complete native LTX step with only one block resident.

Reenter from a saved native latent, execute all transformer blocks and final
projection, perform native CFG and one original Euler update, and compare the
resulting latent bytes. No new model or activation/output archive is created.
"""

import argparse
import inspect
import json
from pathlib import Path

from accelerate import init_empty_weights
from diffusers import (
    FlowMatchEulerDiscreteScheduler,
    LTXPipeline,
    LTXVideoTransformer3DModel,
)
import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import (
    complete_report,
    local_checkpoint,
    save_report,
    source_provenance,
)
from ltx_decoder_capture import REPOSITORY, REVISION
from ltx_step_reentry import checked_latent, checked_scheduler
from stream_checkpoint_block import BlockLoader

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "ltx_step_reentry.py",
    "stream_checkpoint_block.py",
    "experiment_evidence.py",
    "array_evidence_audit.py",
    "ltx_decoder_capture.py",
)


@torch.inference_mode()
def replay_step(args):
    provenance = source_provenance(ROOT, SOURCES)
    parent = complete_report(args.parent)
    settings = parent["settings"]
    if (
        parent["revision"] != REVISION
        or parent["repository"] != REPOSITORY
        or not parent["native_repeat_matches_bytes"]
        or not 1 <= args.step < settings["steps"]
        or settings["guidance_scale"] <= 1
    ):
        raise ValueError(
            "byte-repeated native CFG capture and a noninitial step required"
        )
    prompt = complete_report(args.prompt)
    if (
        digest(args.prompt / "report.json") != parent["prompt_report_sha256"]
        or digest(args.prompt / prompt["arrays"]) != prompt["arrays_sha256"]
    ):
        raise ValueError("native prompt provenance differs")
    checkpoint = local_checkpoint(REPOSITORY, REVISION, args.checkpoint)
    installed = {}
    for label, cls in (
        ("pipeline", LTXPipeline),
        ("transformer", LTXVideoTransformer3DModel),
        ("scheduler", FlowMatchEulerDiscreteScheduler),
    ):
        installed[label] = digest(Path(inspect.getfile(cls)))
        if (
            label != "scheduler"
            and installed[label] != parent[f"installed_{label}_sha256"]
        ):
            raise ValueError(f"installed native {label} differs")
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        scope=__doc__,
        repository=REPOSITORY,
        revision=REVISION,
        step=args.step,
        parent_report_sha256=digest(args.parent / "report.json"),
        installed_source_sha256=installed,
        checkpoint_files_sha256={},
        completed_blocks=[],
        limitations=[
            "One existing short native clip/prompt and one step. Whole-step equality is not independent equality of every hidden tensor, full trajectory quality or a quantized model test.",
            "CUDA is the numerical execution host; its runtime is not target-chip performance. No target energy is measured.",
        ],
    )
    target = args.output / "report.json"
    save_report(target, report)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.cuda.set_per_process_memory_fraction(0.5)
    before = next(
        row for row in parent["capture_steps"] if row["step"] == args.step - 1
    )
    after = next(row for row in parent["capture_steps"] if row["step"] == args.step)
    latent = torch.from_numpy(checked_latent(args.parent, before)).to("cuda")
    expected = checked_latent(args.parent, after)
    scheduler, timesteps, schedule_metadata = checked_scheduler(
        checkpoint, parent, device="cuda"
    )
    scheduler.set_begin_index(args.step)
    report["schedule"] = dict(
        **schedule_metadata,
        timestep=float(timesteps[args.step].cpu()),
        full_timestep_identity=array_identity(timesteps.cpu().numpy()),
        previous_latent_identity=before["latent_identity"],
        expected_latent_identity=after["latent_identity"],
        guidance_rescale=0.0,
        frame_rate=25,
    )
    config = json.loads((checkpoint / "transformer/config.json").read_text())
    with init_empty_weights():
        model = LTXVideoTransformer3DModel.from_config(config)
    model.to(dtype=torch.bfloat16).eval().requires_grad_(False)
    loader = BlockLoader(checkpoint / "transformer")
    handles = []
    try:
        filenames = [
            name
            for name in parent["checkpoint_files_sha256"]
            if name.startswith("transformer/")
            or name == "scheduler/scheduler_config.json"
        ]
        for name in filenames:
            checksum = digest(checkpoint / name)
            if checksum != parent["checkpoint_files_sha256"][name]:
                raise ValueError(f"pinned local checkpoint changed: {name}")
            report["checkpoint_files_sha256"][name] = checksum
            print("VERIFIED_FILE", name, flush=True)
        loader.load(
            model,
            skip=tuple(
                name
                for name, _ in model.named_parameters()
                if name.startswith("transformer_blocks.")
            ),
        )
        for number, block in enumerate(model.transformer_blocks):

            def enter(module, inputs, number=number):
                loader.load(module, f"transformer_blocks.{number}.")

            def leave(module, inputs, output, number=number):
                loader.release(module)
                report["completed_blocks"].append(number)
                print("BLOCK", number, flush=True)

            handles.append(block.register_forward_pre_hook(enter))
            handles.append(block.register_forward_hook(leave))
        with np.load(args.prompt / prompt["arrays"]) as arrays:
            embeddings = torch.cat(
                [
                    torch.from_numpy(arrays[name])
                    for name in ("negative_prompt_embeds", "prompt_embeds")
                ]
            ).to("cuda", torch.bfloat16)
            mask = torch.cat(
                [
                    torch.from_numpy(arrays[name])
                    for name in (
                        "negative_prompt_attention_mask",
                        "prompt_attention_mask",
                    )
                ]
            ).to("cuda", torch.bool)
        timestep = timesteps[args.step]
        with model.cache_context("cond_uncond"):
            noise = model(
                hidden_states=torch.cat([latent] * 2).to(torch.bfloat16),
                encoder_hidden_states=embeddings,
                timestep=timestep.expand(2),
                encoder_attention_mask=mask,
                num_frames=(settings["frames"] - 1) // 8 + 1,
                height=settings["height"] // 32,
                width=settings["width"] // 32,
                rope_interpolation_scale=(8 / 25, 32, 32),
                return_dict=False,
            )[0].float()
        unconditioned, conditioned = noise.chunk(2)
        guided = unconditioned + settings["guidance_scale"] * (
            conditioned - unconditioned
        )
        result = scheduler.step(guided, timestep, latent, return_dict=False)[0]
        actual = result.float().cpu().numpy()
        assert report["completed_blocks"] == list(range(config["num_layers"]))
        report["actual_latent_identity"] = array_identity(actual)
        report["whole_step_latent_matches_bytes"] = (
            actual.tobytes() == expected.tobytes()
        )
        report["noise_prediction_identity"] = array_identity(noise.cpu().numpy())
        report["guided_prediction_identity"] = array_identity(guided.cpu().numpy())
        report["maximum_absolute_latent_error"] = float(np.abs(actual - expected).max())
        if not report["whole_step_latent_matches_bytes"]:
            raise ValueError(
                "streamed full-step latent differs from original native bytes"
            )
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
    parser.add_argument("--step", type=int, default=21)
    parser.add_argument("--output", required=True, type=Path)
    replay_step(parser.parse_args())


if __name__ == "__main__":
    main()
