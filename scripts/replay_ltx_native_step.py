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
    "ltx_projection_quality.py",
    "affine_coordinate_sources.py",
    "affine_projection_work.py",
    "cuda_affine_group.py",
    "current_mean_correction.py",
    "floating_mean_bypass.py",
    "folded_coordinate_sources.py",
    "fp32_affine_range.py",
    "bounded_projection_refinement.py",
    "high_fifo_reference.py",
    "binary_high_state.py",
    "unsigned_affine9.py",
    "post_affine_control.py",
    "producer_affine_quant.py",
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
    if args.projection_modes:
        if args.cuda_receiver is None:
            raise ValueError(
                "a successful CUDA receiver gate is required for interventions"
            )
        gate = json.loads(args.cuda_receiver.read_text())
        assert gate["status"] == "complete" and len(gate["calls"]) == 12
        assert gate["native_parent_sha256"] == digest(args.parent / "report.json")
        assert all(
            row["all_integer_and_scaled_words_exact"]
            and row["affine9_final_fp32_matches_parent"]
            for row in gate["calls"]
        )
        for name in (
            "cuda_affine_group.py",
            "bounded_projection_refinement.py",
            "unsigned_affine9.py",
            "post_affine_control.py",
            "producer_affine_quant.py",
        ):
            assert gate["source_sha256"][name] == digest(ROOT / "scripts" / name)
    if any(mode.endswith("-source-mean") for mode in args.projection_modes):
        if args.mean_receiver is None:
            raise ValueError("a successful current-mean receiver gate is required")
        mean_gate = json.loads(args.mean_receiver.read_text())
        assert mean_gate["status"] == "complete" and len(mean_gate["calls"]) == 12
        assert mean_gate["native_parent_sha256"] == digest(args.parent / "report.json")
        assert mean_gate["receiver_sha256"] == gate["receiver_sha256"]
        assert all(
            row["baseline_a8_a9_bitwise_match_existing_cuda_receiver"]
            for row in mean_gate["calls"]
        )
        for name in ("current_mean_correction.py", "cuda_affine_group.py"):
            assert mean_gate["source_sha256"][name] == digest(ROOT / "scripts" / name)
    if any(mode.endswith("-floating-mean") for mode in args.projection_modes):
        if args.folded_receiver is None:
            raise ValueError("a successful folded-mean receiver gate is required")
        folded_gate = json.loads(args.folded_receiver.read_text())
        assert folded_gate["status"] == "complete" and len(folded_gate["calls"]) == 12
        assert folded_gate["folded_mean_bypass"]
        assert folded_gate["native_parent_sha256"] == digest(
            args.parent / "report.json"
        )
        assert folded_gate["receiver_sha256"] == gate["receiver_sha256"]
        for row in folded_gate["calls"]:
            assert row["baseline_a8_a9_bitwise_match_existing_cuda_receiver"]
            assert {(item["bits"], item["mode"]) for item in row["outputs"]} >= {
                (8, "folded-source"),
                (9, "folded-source"),
            }
        for name in ("floating_mean_bypass.py", "cuda_affine_group.py"):
            assert folded_gate["source_sha256"][name] == digest(ROOT / "scripts" / name)
    if any("-fp32-" in mode for mode in args.projection_modes):
        if args.fp32_range_receiver is None:
            raise ValueError("a successful FP32-range receiver gate is required")
        range_gate = json.loads(args.fp32_range_receiver.read_text())
        assert range_gate["status"] == "complete" and len(range_gate["calls"]) == 12
        assert range_gate["native_parent_sha256"] == digest(args.parent / "report.json")
        assert range_gate["receiver_sha256"] == gate["receiver_sha256"]
        assert all(
            row["all_four_reference_paths_match_existing_cuda_bytes"]
            for row in range_gate["calls"]
        )
        assert range_gate["source_sha256"]["fp32_affine_range.py"] == digest(
            ROOT / "scripts/fp32_affine_range.py"
        )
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
        interventions=[],
        cuda_receiver_sha256=digest(args.cuda_receiver) if args.cuda_receiver else None,
        fp32_range_receiver_sha256=digest(args.fp32_range_receiver)
        if args.fp32_range_receiver
        else None,
        mean_receiver_sha256=digest(args.mean_receiver) if args.mean_receiver else None,
        folded_receiver_sha256=digest(args.folded_receiver)
        if args.folded_receiver
        else None,
        projection_reference_sha256=digest(args.projection_reference)
        if args.projection_reference
        else None,
        limitations=[
            "One existing short native clip/prompt and one step. Native whole-step equality is not independent equality of every hidden tensor. Optional interventions measure one-step changes, not full trajectory or generated-video quality.",
            "Interventions replace only self-attention output and FFN last projections in all48 blocks; other operations retain native BF16 execution. W8/A8/A9 use general containing FP32 range scales, not POT or fitted activation calibration. Host quantization/statistics cost is not hardware cost.",
            "The unquantized-source W8 control also uses explicit K256 ordered FP32 accumulation, so its difference from native includes changed accumulation arithmetic as well as weight quantization.",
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
    current_blocks = report["completed_blocks"]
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
                current_blocks.append(number)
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
        if args.projection_modes:
            from ltx_projection_quality import metrics, override_projections

            def predict():
                with model.cache_context("cond_uncond"):
                    prediction = model(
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
                unconditional, conditional = prediction.chunk(2)
                guided_prediction = unconditional + settings["guidance_scale"] * (
                    conditional - unconditional
                )
                fresh_scheduler, fresh_times, _ = checked_scheduler(
                    checkpoint, parent, device="cuda"
                )
                fresh_scheduler.set_begin_index(args.step)
                updated = fresh_scheduler.step(
                    guided_prediction, fresh_times[args.step], latent, return_dict=False
                )[0]
                return prediction, guided_prediction, updated

            reference_controls = {}
            if args.projection_reference:
                reference = json.loads(args.projection_reference.read_text())
                assert (
                    reference["status"] == "complete" and reference["step"] == args.step
                )
                assert (
                    reference["parent_report_sha256"] == report["parent_report_sha256"]
                )
                for name in (
                    "noise_prediction_identity",
                    "guided_prediction_identity",
                    "actual_latent_identity",
                ):
                    assert reference[name] == report[name]
                reference_controls = {
                    item["mode"]: item for item in reference["interventions"]
                }
                report["reference_native_identities_match"] = True
            expected_weight_grids = None
            for mode in args.projection_modes:
                current_blocks = []
                projections = []
                with override_projections(
                    model, mode, projections, guidance_scale=settings["guidance_scale"]
                ):
                    modified_noise, modified_guided, modified_latent = predict()
                assert current_blocks == list(range(config["num_layers"]))
                assert len(projections) == 2 * config["num_layers"]
                grids = [row["weight_grid_sha256"] for row in projections]
                if expected_weight_grids is None:
                    expected_weight_grids = grids
                assert grids == expected_weight_grids
                entry = dict(
                    mode=mode,
                    completed_blocks=current_blocks,
                    projections=projections,
                    unconditioned_prediction=metrics(modified_noise[:1], noise[:1]),
                    conditioned_prediction=metrics(modified_noise[1:], noise[1:]),
                    full_prediction=metrics(modified_noise, noise),
                    guided_prediction=metrics(modified_guided, guided),
                    update=metrics(modified_latent - latent, result - latent),
                    latent=metrics(modified_latent, result),
                )
                prior = reference_controls.get(mode)
                entry["existing_control_bitwise_regression"] = None
                if prior:
                    for name in (
                        "full_prediction",
                        "guided_prediction",
                        "update",
                        "latent",
                    ):
                        assert entry[name]["identity"] == prior[name]["identity"], (
                            mode,
                            name,
                        )
                    for actual_projection, previous_projection in zip(
                        projections, prior["projections"], strict=True
                    ):
                        for name in (
                            "output_bf16_bits_identity",
                            "source_payload_sha256",
                            "weight_grid_sha256",
                        ):
                            assert (
                                actual_projection[name] == previous_projection[name]
                            ), (mode, actual_projection["block"], name)
                    entry["existing_control_bitwise_regression"] = True
                report["interventions"].append(entry)
                save_report(target, report)
                print(
                    "INTERVENTION",
                    mode,
                    entry["guided_prediction"]["relative_l2"],
                    entry["update"]["relative_l2"],
                    entry["latent"]["relative_l2"],
                    flush=True,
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
    parser.add_argument("--cuda-receiver", type=Path)
    parser.add_argument("--projection-reference", type=Path)
    parser.add_argument("--mean-receiver", type=Path)
    parser.add_argument("--folded-receiver", type=Path)
    parser.add_argument("--fp32-range-receiver", type=Path)
    parser.add_argument(
        "--projection-modes",
        nargs="+",
        choices=(
            "w8",
            "a8w8",
            "a9w8",
            "a8w8-source-mean",
            "a9w8-source-mean",
            "a8w8-floating-mean",
            "a9w8-floating-mean",
            "d4d-m9d8w8-floating-mean",
            "a8w8-fp32-floating-mean",
            "a9w8-fp32-floating-mean",
            "d4d-m9d8w8-fp32-floating-mean",
            "d4d-w8",
            "d4d-a8w8",
            "d4d-a9w8",
            "d4d-m9d8w8",
            "d4d-m8d9w8",
        ),
        default=[],
    )
    args = parser.parse_args()
    if len(args.projection_modes) != len(set(args.projection_modes)):
        parser.error("projection modes must be distinct")
    replay_step(args)


if __name__ == "__main__":
    main()
