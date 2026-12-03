#!/usr/bin/env python3
"""Run complete LTX generation with live residual-projection precision choices.

Uses cached checkpoints and matched native prompt/noise. Low-precision operands
are reconstructed into BF16 for the explicit receiving backend. This is an
operand-only control, not packed partial arithmetic or target energy/timing.
"""

import argparse
from contextlib import contextmanager, ExitStack
from importlib.metadata import version
import inspect
import json
from math import ceil, prod
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch
from diffusers import (
    AutoencoderKLLTXVideo,
    FlowMatchEulerDiscreteScheduler,
    LTXPipeline,
    LTXVideoTransformer3DModel,
)

from array_evidence_audit import digest, scalar_metrics
from ltx_decoder_capture import REPOSITORY, REVISION
from ltx_projection_context import ExecutionState, modified, prepare
from ltx_rms_statistics import SUPPORTED_FORWARD_SHA256
from ltx_vae_execution import configure, require_matching, settings as vae_settings
from projection_receiving_backend import BACKENDS, ReceivingBackend

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    "original",
    "w8-a16",
    "w8-panel-a16",
    "w8-a8-rne",
    "w8-a8-sr16",
    "w8-adaptive",
    "fp8-a16",
    "fp8-panel-a16",
    "fp8-a8",
)
SOURCES = (
    "ltx_adaptive_projection.py",
    "ltx_projection_context.py",
    "ltx_rms_statistics.py",
    "rms_norm_statistics.py",
    "ltx_vae_execution.py",
    "projection_mixed_precision.py",
    "projection_risk_torch.py",
    "projection_receiving_backend.py",
    "projection_probe_data.py",
    "projection_fp8.py",
    "projection_scale_formats.py",
    "stochastic_projection_risk.py",
    "block_scale_formats.py",
    "array_evidence_audit.py",
    "ltx_decoder_capture.py",
)


def save(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_report(directory):
    report = json.loads((directory / "report.json").read_text())
    if report["status"] != "complete":
        raise ValueError("complete reference evidence required")
    return report


def latent_metrics(actual, expected):
    result = scalar_metrics(actual, expected)
    result.pop("psnr_unit_range")
    result["identical_bytes"] = (
        actual.dtype == expected.dtype
        and actual.shape == expected.shape
        and actual.tobytes() == expected.tobytes()
    )
    return result


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--probe-audit", type=Path, required=True)
    parser.add_argument("--reference-case", type=Path)
    parser.add_argument("--weight-baseline-case", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--row-batch", type=int, default=128)
    parser.add_argument(
        "--selection-granularity",
        choices=("panel", "row", "row-bound"),
        default="panel",
    )
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--activation-seed", type=int, default=830291)
    parser.add_argument(
        "--activation-scale-format", choices=("pot", "dyadic3", "linear"), default="pot"
    )
    parser.add_argument(
        "--residual-statistics",
        choices=("recomputed", "producer-rms"),
        default="recomputed",
    )
    parser.add_argument(
        "--receiving-backend", choices=BACKENDS, default="torch-bf16linear"
    )
    parser.add_argument("--engine-library", type=Path)
    parser.add_argument(
        "--receiving-layout", choices=("panels", "row-wide"), default="panels"
    )
    parser.add_argument(
        "--vae-tiling",
        action="store_true",
        help="use identical bounded spatial/temporal VAE tiles in every paired case",
    )
    return parser.parse_args()


def require_statistic_mode(args):
    if args.residual_statistics == "producer-rms" and (
        args.case not in ("w8-panel-a16", "w8-adaptive")
        or args.selection_granularity != "row-bound"
        or args.weight_baseline_case is None
    ):
        raise ValueError(
            "producer RMS mode needs an explicit W8 A16/adaptive whole-row case and weight baseline"
        )


def require_scale_mode(args):
    format = getattr(args, "activation_scale_format", "pot")
    if format not in ("pot", "dyadic3", "linear") or (
        format != "pot" and args.case != "w8-a8-rne"
    ):
        raise ValueError("general source scales require the uniform W8A8 RNE case")


def require_unchanged_producer_control(report):
    if (
        report["settings"]["residual_statistics"] != "producer-rms"
        or report["case"] != "w8-panel-a16"
    ):
        return
    same = (
        bool(report["steps"])
        and all(
            step["latent_metrics_vs_weight_baseline_case"]["identical_bytes"]
            for step in report["steps"]
        )
        and report["weight_baseline_frame_bytes_match"]
    )
    if not same:
        raise ValueError(
            "producer A16 control changed the paired weight-baseline trajectory/frames"
        )
    report["producer_a16_matches_weight_baseline_bytes"] = True


class Evidence:
    def __init__(self, args):
        self.args = args
        require_statistic_mode(args)
        require_scale_mode(args)
        self.capture = read_report(args.capture)
        self.prompt = read_report(args.prompt)
        self.probe = read_report(args.probe)
        audit = read_report(args.probe_audit)
        if (
            not self.capture["native_repeat_matches_bytes"]
            or not self.prompt["native_repeat_matches_bytes"]
            or self.capture["prompt_report_sha256"]
            != digest(args.prompt / "report.json")
            or audit["probe_report_sha256"] != digest(args.probe / "report.json")
            or self.probe["capture_report_sha256"]
            != digest(args.capture / "report.json")
        ):
            raise ValueError(
                "matching byte-checked native capture/prompt and independently audited probe required"
            )
        if (
            args.row_batch < 1
            or not 0 <= args.tolerance < 1
            or args.case != "original"
            and args.reference_case is None
        ):
            raise ValueError(
                "positive row batch, finite local tolerance and native video reference required"
            )
        if (
            args.case in ("original", "w8-a16", "fp8-a16")
            and args.receiving_backend != "torch-bf16linear"
        ):
            raise ValueError(
                "monolithic native/weight controls keep their native Torch arithmetic; use panel controls for explicit engines"
            )
        self.references = {}
        if args.receiving_layout == "row-wide" and (
            args.case in ("original", "w8-a16", "fp8-a16")
            or args.case == "w8-adaptive"
            and args.selection_granularity == "panel"
        ):
            raise ValueError(
                "row-wide execution requires an explicit row-uniform receiving case"
            )
        self.vae_execution = vae_settings(args.vae_tiling)
        self.weight_format = "fp8-e4m3" if args.case.startswith("fp8-") else "int8"
        self.activation_format = "fp8-e4m3" if args.case == "fp8-a8" else "int8"
        for label, directory in [
            ("native", args.reference_case),
            ("weight_baseline", args.weight_baseline_case),
        ]:
            if directory is not None:
                report = read_report(directory)
                require_matching(self.vae_execution, report)
                if label == "weight_baseline" and report["case"] != (
                    "fp8-a16" if self.weight_format == "fp8-e4m3" else "w8-a16"
                ):
                    raise ValueError(
                        "paired weight-only control uses a different operand format"
                    )
                if report["capture_report_sha256"] != digest(
                    args.capture / "report.json"
                ):
                    raise ValueError(
                        "reference case used a different native trajectory"
                    )
                if label == "native" and (
                    report["case"] != "original"
                    or not report["all_native_steps_match_bytes"]
                ):
                    raise ValueError(
                        "native reference case must match every captured trajectory state"
                    )
                self.references[label] = (directory, report)
        if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
            raise ValueError("commit numerical experiment source before running a case")
        self.backend = ReceivingBackend(args.receiving_backend, args.engine_library)
        args.output.mkdir(parents=True, exist_ok=False)
        self.target = args.output / "report.json"
        self.state = ExecutionState()
        self.report = {
            "status": "running",
            "scope": __doc__,
            "case": args.case,
            "experiments": {
                "commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
                "dirty": False,
            },
            "source_sha256": {
                name: digest(ROOT / "scripts" / name) for name in SOURCES
            },
            "software": {
                name: version(name)
                for name in (
                    "torch",
                    "numpy",
                    "diffusers",
                    "transformers",
                    "accelerate",
                    "safetensors",
                )
            },
            "capture_report_sha256": digest(args.capture / "report.json"),
            "prompt_report_sha256": digest(args.prompt / "report.json"),
            "probe_report_sha256": digest(args.probe / "report.json"),
            "probe_audit_sha256": digest(args.probe_audit / "report.json"),
            "reference_report_sha256": {
                name: digest(directory / "report.json")
                for name, (directory, report) in self.references.items()
            },
            "settings": {
                **{
                    key: value
                    for key, value in self.capture["settings"].items()
                    if key not in ("selected_steps", "rows_per_projection")
                },
                "policy_scope": "all current rows of all targeted invocations",
                "row_batch": args.row_batch,
                "selection_granularity": args.selection_granularity,
                "local_tolerance": args.tolerance,
                "activation_seed": args.activation_seed,
                "activation_scale_format": args.activation_scale_format,
                "residual_statistics": args.residual_statistics,
                "versioned_activation_tensors": args.residual_statistics
                == "producer-rms",
                "rms_forward_sha256": (
                    SUPPORTED_FORWARD_SHA256
                    if args.residual_statistics == "producer-rms"
                    else None
                ),
                "output_type": "np",
                "receiving_backend": args.receiving_backend,
                "receiving_layout": args.receiving_layout,
                "vae_execution": self.vae_execution,
                "weight_format": (
                    "native" if args.case == "original" else self.weight_format
                ),
                "activation_format": (
                    "bf16"
                    if args.case
                    in (
                        "original",
                        "w8-a16",
                        "fp8-a16",
                        "w8-panel-a16",
                        "fp8-panel-a16",
                    )
                    else self.activation_format
                ),
            },
            "phase": "initializing",
            "receiving_arithmetic": self.backend.record,
            "preparation": [],
            "calls": [],
            "steps": [],
            "installed_sources": {},
            "limitations": [
                "Local probability budget does not certify complete-network accuracy",
                "Paired latent/pixel fidelity is not a distributional generation-quality benchmark",
                "BF16 linear execution is an operand-only control; packed INT8 partial sums/scales are not modeled",
                "General-scale integer grids incur an additional BF16 reconstruction rounding in this operand-only control",
                "Disjoint receiving work does not eliminate gather, packing, mode-switch or RNG costs",
                "GPU/CPU-offload time is not target hardware speed/energy",
                "VAE tiling is an explicit matched decoder execution mode, not numerically equivalent to untiled decoding",
                "Producer RMS domain flags and statistic lifetimes are extra prototype operations; future fused hardware costs are not measured",
            ],
        }
        self.flush()

    def flush(self):
        save(self.target, self.report)

    def collect(self, summary, arrays):
        summary = dict(summary, receiving_backend=self.args.receiving_backend)
        for field in (
            "residual_norm_read_values",
            "producer_statistic_rows",
            "producer_domain_values_checked",
        ):
            summary.setdefault(field, 0)
        if arrays:
            filename = f'call{len(self.report["calls"]):04d}.npz'
            np.savez_compressed(self.args.output / filename, **arrays)
            summary.update(
                arrays=filename, arrays_sha256=digest(self.args.output / filename)
            )
        k = summary["input_shape"][-1]
        windows = summary["total_windows"]
        low = summary["low_windows"]
        summary["baseline_k128_partial_vectors"] = windows * ceil(k / 128)
        summary["proposed_k256_or_k128_partial_vectors"] = low * ceil(k / 256) + (
            windows - low
        ) * ceil(k / 128)
        self.report["calls"].append(summary)

    def callback(self, pipeline, step, timestep, values):
        if self.state.step != step:
            raise ValueError(
                "pipeline step counter diverged from live projection state"
            )
        original = self.capture["capture_steps"][step]
        if float(timestep.cpu()) != original["timestep"]:
            raise ValueError("inference schedule differs from the native reference")
        raw = values["latents"].detach().float().cpu().numpy()
        filename = f"step{step:03d}.npz"
        np.savez_compressed(self.args.output / filename, latent=raw)
        if digest(self.args.capture / original["arrays"]) != original["arrays_sha256"]:
            raise ValueError("native captured trajectory container changed")
        with np.load(self.args.capture / original["arrays"]) as archive:
            reference = archive["latent"]
        metric = latent_metrics(raw, reference)
        if self.args.case == "original" and not metric["identical_bytes"]:
            raise ValueError(
                "fresh native trajectory differs from the captured native bytes"
            )
        row = {
            "step": step,
            "timestep": float(timestep.cpu()),
            "arrays": filename,
            "arrays_sha256": digest(self.args.output / filename),
            "latent_metrics_vs_native": metric,
        }
        for label, (directory, report) in self.references.items():
            item = report["steps"][step]
            if digest(directory / item["arrays"]) != item["arrays_sha256"]:
                raise ValueError("reference trajectory container changed")
            with np.load(directory / item["arrays"]) as archive:
                row["latent_metrics_vs_" + label + "_case"] = latent_metrics(
                    raw, archive["latent"]
                )
        self.report["steps"].append(row)
        self.state.step = step + 1
        self.flush()
        print(
            "STEP",
            self.args.case,
            step,
            "native_relative_mse",
            metric["relative_mse"],
            flush=True,
        )
        return values

    def finish(self, frames):
        if not np.isfinite(frames).all() or frames.min() < 0 or frames.max() > 1:
            raise ValueError(
                "decoded native pipeline frames are outside finite unit range"
            )
        np.savez_compressed(self.args.output / "frames.npz", frames=frames)
        self.report.update(
            frames="frames.npz",
            frames_sha256=digest(self.args.output / "frames.npz"),
            frame_shape=list(frames.shape),
            paired_pixel_fidelity={},
        )
        for label, (directory, report) in self.references.items():
            if digest(directory / report["frames"]) != report["frames_sha256"]:
                raise ValueError("reference decoded frame container changed")
            with np.load(directory / report["frames"]) as archive:
                if label == "weight_baseline":
                    reference = archive["frames"]
                    self.report["weight_baseline_frame_bytes_match"] = (
                        frames.dtype == reference.dtype
                        and frames.shape == reference.shape
                        and frames.tobytes() == reference.tobytes()
                    )
                self.report["paired_pixel_fidelity"][label] = scalar_metrics(
                    frames, archive["frames"]
                )
        if len(self.report["steps"]) != self.capture["settings"]["steps"]:
            raise ValueError("incomplete denoising trajectory")
        expected = self.capture["block_count"] * 2
        for step in range(len(self.report["steps"])):
            rows = [r for r in self.report["calls"] if r["step"] == step]
            if len(rows) != expected or len({r["name"] for r in rows}) != expected:
                raise ValueError(
                    "target projection inventory differs from the complete native step"
                )
        self.report["all_native_steps_match_bytes"] = all(
            r["latent_metrics_vs_native"]["identical_bytes"]
            for r in self.report["steps"]
        )
        require_unchanged_producer_control(self.report)
        counters = (
            "low_windows",
            "total_windows",
            "receiving_products",
            "receiving_macs",
            "materialized_source_gather_values",
            "generated_rng_values",
            "useful_rng_source_values",
            "baseline_k128_partial_vectors",
            "proposed_k256_or_k128_partial_vectors",
            "residual_norm_read_values",
            "producer_statistic_rows",
            "producer_domain_values_checked",
        )
        self.report["totals"] = {
            name: sum(row.get(name, 0) for row in self.report["calls"])
            for name in counters
        }
        self.report["status"] = "complete"
        self.report["phase"] = "complete"
        self.flush()
        print(
            "COMPLETE", self.args.case, self.report["paired_pixel_fidelity"], flush=True
        )


@contextmanager
def counted(model, weights, evidence):
    handles = []

    def hook(entry):
        def collect(layer, args, result):
            shape = args[0].shape
            m, k, n = prod(shape[:-1]), shape[-1], result.shape[-1]
            evidence.collect(
                {
                    "step": evidence.state.step,
                    "block": entry["block"],
                    "operation": entry["operation"],
                    "name": entry["checkpoint_key"].removesuffix(".weight"),
                    "input_shape": list(shape),
                    "output_shape": list(result.shape),
                    "mode": "monolithic-a16",
                    "rounding": None,
                    "row_batch": None,
                    "low_windows": 0,
                    "total_windows": m * ceil(n / 128),
                    "receiving_products": 1,
                    "receiving_macs": m * k * n,
                    "materialized_source_gather_values": 0,
                    "source_gather_policy": "none",
                    "generated_rng_values": 0,
                    "useful_rng_source_values": 0,
                },
                {},
            )

        return collect

    try:
        for entry in weights:
            module = model.get_submodule(
                entry["checkpoint_key"].removesuffix(".weight")
            )
            handles.append(module.register_forward_hook(hook(entry)))
        yield
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def main():
    args = arguments()
    evidence = Evidence(args)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    checkpoint = (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + REPOSITORY.replace("/", "--"))
        / "snapshots"
        / REVISION
    )
    try:
        evidence.report["phase"] = "checking_local_weights"
        evidence.flush()
        for relative, expected in evidence.capture["checkpoint_files_sha256"].items():
            if digest(checkpoint / relative) != expected:
                raise ValueError("local checkpoint differs from native capture")
        evidence.report["phase"] = "loading_models"
        evidence.flush()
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
        configure(vae, evidence.vae_execution)
        targets = {}
        if args.case != "original":
            evidence.report["phase"] = "preparing_fixed_weights"
            evidence.flush()
            targets, evidence.report["preparation"] = prepare(
                transformer,
                evidence.probe,
                args.probe,
                weight_format=evidence.weight_format,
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
        for label, model in [
            ("pipeline", pipe),
            ("transformer", transformer),
            ("vae", vae),
        ]:
            path = Path(inspect.getfile(type(model)))
            name = f"installed_{label}.py"
            shutil.copyfile(path, args.output / name)
            evidence.report["installed_sources"][label] = {
                "file": name,
                "sha256": digest(path),
            }
        prompt_path = args.prompt / evidence.prompt["arrays"]
        if digest(prompt_path) != evidence.prompt["arrays_sha256"]:
            raise ValueError("native prompt tensor container changed")
        with np.load(prompt_path) as archive:
            prompt = {
                key: torch.from_numpy(archive[key]).to(
                    "cuda", dtype=torch.bool if "mask" in key else torch.bfloat16
                )
                for key in (
                    "prompt_embeds",
                    "negative_prompt_embeds",
                    "prompt_attention_mask",
                    "negative_prompt_attention_mask",
                )
            }
        evidence.report["phase"] = "generating"
        evidence.flush()
        cfg = evidence.capture["settings"]
        with ExitStack() as stack:
            if args.residual_statistics == "producer-rms":
                stack.enter_context(torch.inference_mode(False))
                stack.enter_context(torch.no_grad())
            if args.case in ("original", "w8-a16", "fp8-a16"):
                stack.enter_context(
                    counted(transformer, evidence.probe["weights"], evidence)
                )
            else:
                mode = (
                    "panel-a16"
                    if args.case in ("w8-panel-a16", "fp8-panel-a16")
                    else "adaptive-a8" if args.case == "w8-adaptive" else "uniform-a8"
                )
                stack.enter_context(
                    modified(
                        transformer,
                        targets,
                        evidence.state,
                        evidence.collect,
                        mode=mode,
                        rounding=(
                            "rne" if args.case in ("w8-a8-rne", "fp8-a8") else "sr16"
                        ),
                        tolerance=args.tolerance,
                        row_batch=args.row_batch,
                        granularity=args.selection_granularity,
                        receiving_layout=args.receiving_layout,
                        activation_format=evidence.activation_format,
                        activation_scale_format=args.activation_scale_format,
                        residual_statistics=args.residual_statistics,
                        seed=args.activation_seed,
                        linear=evidence.backend,
                    )
                )
            frames = pipe(
                **prompt,
                height=cfg["height"],
                width=cfg["width"],
                num_frames=cfg["frames"],
                num_inference_steps=cfg["steps"],
                guidance_scale=cfg["guidance_scale"],
                output_type="np",
                generator=torch.Generator("cuda").manual_seed(cfg["seed"]),
                callback_on_step_end=evidence.callback,
                callback_on_step_end_tensor_inputs=["latents"],
            ).frames
        evidence.finish(frames)
    except Exception as error:
        evidence.report.update(
            status="failed",
            failure={"type": type(error).__name__, "message": str(error)},
        )
        evidence.flush()
        raise


if __name__ == "__main__":
    main()
