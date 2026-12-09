"""Matched-input SANA-Sprint denoiser outputs with current activation ranges.

Native1–4-step schedules only. Low modes reconstruct INT4/INT8 activation
inputs before existing BF16 operations; they are not integer hardware kernels.
The probe returns the high output, so every low output sees a high-path input.
"""

import argparse
import gzip
from importlib.metadata import version
import inspect
import json
from pathlib import Path
import sys

import numpy as np
import torch

from activation_fake_quantization import ActivationMode, activation_modes
from array_evidence_audit import array_identity, digest
from experiment_evidence import local_checkpoint, save_report, source_provenance
from matched_fidelity_probe import MatchedFidelityProbe, host
from modern_models import SANA
from sana_component_pipeline import generate, load_pipeline
from sana_projection_capture import PINNED_FILES, PROMPT

ROOT = Path(__file__).resolve().parents[1]


def imported_sources():
    """Record all loaded local script modules, including transitive adapters."""
    scripts = ROOT / "scripts"
    return sorted({Path(module.__file__).name for module in list(sys.modules.values())
                   if getattr(module, "__file__", None)
                   and Path(module.__file__).resolve().parent == scripts.resolve()
                   and Path(module.__file__).suffix == ".py"})


def storage_check(directory, budget):
    size = sum(path.stat().st_size for path in directory.iterdir() if path.is_file())
    if size > budget:
        raise ValueError("capture exceeded its declared local storage budget")
    return size


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--seeds", type=int, nargs="+", default=(247019, 247020))
    parser.add_argument("--steps", type=int, nargs="+", default=(2, 4))
    parser.add_argument("--bits", type=int, nargs="+", default=(8, 4))
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--storage-mib", type=int, default=32)
    args = parser.parse_args()
    if any(n not in (1, 2, 3, 4) for n in args.steps) or any(b not in (4, 8) for b in args.bits):
        parser.error("native1–4 steps and diagnostic activation bits4/8 required")
    if args.group_size < 1 or args.storage_mib < 1:
        parser.error("positive group size and storage budget required")
    if any(len(values) != len(set(values)) for values in (args.steps, args.seeds, args.bits)):
        parser.error("duplicate steps, seeds or bit modes would overwrite evidence")
    if not torch.cuda.is_available():
        raise ValueError("CUDA required; the model is streamed to GPU without a CPU replica")
    provenance = source_provenance(ROOT, imported_sources())
    checkpoint = local_checkpoint(*SANA, override=args.checkpoint)
    expected = {name: value for name, value in PINNED_FILES.items() if not name.startswith("vae/")}
    if any(not (checkpoint / name).is_file() for name in expected):
        raise ValueError("required pinned files are absent locally; downloads are disabled")
    args.output.mkdir(parents=True, exist_ok=False)
    report_path = args.output / "report.json"
    report = dict(status="running", **provenance, repository=SANA[0], revision=SANA[1],
                  prompt=args.prompt, group_size=args.group_size, bits=args.bits,
                  seeds=args.seeds, native_steps=args.steps, height=1024, width=1024,
                  guidance_scale=4.5, runs=[],
                  versions={name: version(name) for name in ("torch", "numpy", "diffusers", "transformers", "accelerate", "safetensors")},
                  limits=[
                      "One prompt/two declared seeds; paired outputs on native high trajectories, not modified-model quality.",
                      "Only Linear and dense1x1 Conv2d activation inputs change; weights, attention products and other operations retain existing arithmetic.",
                      "INT4/INT8 reconstruction executes through BF16 Torch operations; no native integer timing, accumulator or NPU-energy claim.",
                      "Copied inputs and read-only high return must reproduce the unhooked trajectory's final bytes.",
                      "Model timestep coordinates are recorded, not silently replaced by uniform step indices.",
                      "All paired probe evaluations are diagnostic work, not claimed free runtime observations.",
                      "Per-layer ranges follow each low run's internal trajectory, not paired high-layer inputs.",
                  ])
    save_report(report_path, report)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.5)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    try:
        hashes = {name: digest(checkpoint / name, release_cache=True) for name in expected}
        if hashes != expected:
            raise ValueError("local checkpoint contents differ from pinned hashes")
        report["checkpoint_files_sha256"] = hashes
        settings = dict(prompt=args.prompt, steps=args.steps[0], seed=args.seeds[0],
                        height=1024, width=1024, guidance_scale=4.5)
        pipe, prompt, mask, loading = load_pipeline(checkpoint, settings)
        report["component_loading"] = loading
        report["scheduler_configuration"] = dict(pipe.scheduler.config)
        default_intermediate = inspect.signature(type(pipe).__call__).parameters["intermediate_timesteps"].default
        report["two_step_intermediate_default"] = default_intermediate
        report["limits"].append("SCM redraws sampling noise between steps; temporal smoothness is an unverified premise.")
        report["cuda_device"] = torch.cuda.get_device_name()
        report["cuda_runtime"] = torch.version.cuda
        report["cudnn_version"] = torch.backends.cudnn.version()
        report["source_sha256"].update(source_provenance(ROOT, imported_sources())["source_sha256"])
        mode = ActivationMode(group_size=args.group_size)
        original = pipe.transformer.forward
        shared = {}
        for steps in args.steps:
            for seed in args.seeds:
                settings.update(steps=steps, seed=seed,
                                intermediate_timesteps=default_intermediate if steps == 2 else None)
                native = host(generate(pipe, prompt, mask, settings))
                schedule = host(pipe.scheduler.timesteps).tolist()
                probe = MatchedFidelityProbe(original, mode, tuple(args.bits), shared=shared)
                try:
                    with activation_modes(pipe.transformer, mode) as selected:
                        pipe.transformer.forward = probe
                        paired = host(generate(pipe, prompt, mask, settings))
                finally:
                    pipe.transformer.forward = original
                    mode.bits = None
                if len(probe.records) != steps:
                    raise ValueError("executed denoiser calls differ from native step count")
                if not np.array_equal(native.view(np.uint32), paired.view(np.uint32)):
                    raise ValueError("matched-input probe changed the native trajectory bytes")
                if not all(row["outputs"]["high"]["finite"] for row in probe.records):
                    raise ValueError("nonfinite high reference output")
                arrays = dict(probe.arrays, native_final=native)
                filename = f"steps{steps}-seed{seed}.npz"
                np.savez_compressed(args.output / filename, **arrays)
                run = dict(seed=seed, steps=steps, arrays=filename,
                           arrays_sha256=digest(args.output / filename),
                           native_final=array_identity(native), paired_matches_native_bytes=True,
                           selected_modules=selected, calls=probe.records)
                run.update(intermediate_timesteps=settings["intermediate_timesteps"],
                           sampler_timesteps=schedule)
                if "conditioning" not in report:
                    np.savez_compressed(args.output / "conditioning.npz", **shared)
                    report.update(conditioning="conditioning.npz",
                                  conditioning_sha256=digest(args.output / "conditioning.npz"))
                if "selected_module_geometry" not in report:
                    geometry = {}
                    for name in selected:
                        layer = pipe.transformer.get_submodule(name)
                        if isinstance(layer, torch.nn.Linear):
                            geometry[name] = dict(kind="linear", input_features=layer.in_features,
                                                  output_features=layer.out_features)
                        else:
                            geometry[name] = dict(kind="conv2d", input_channels=layer.in_channels,
                                                  output_channels=layer.out_channels, groups=layer.groups,
                                                  kernel=list(layer.kernel_size), stride=list(layer.stride),
                                                  padding=list(layer.padding), dilation=list(layer.dilation))
                    report["selected_module_geometry"] = geometry
                # Qualify the labels shared by different native trajectories.
                for row in mode.records:
                    row.update(seed=seed, steps=steps)
                statistics = args.output / f"steps{steps}-seed{seed}-quantizer.json.gz"
                with gzip.open(statistics, "wt", compresslevel=6) as stream:
                    json.dump(mode.records, stream, allow_nan=False, separators=(",", ":"))
                run.update(quantizer_statistics=statistics.name,
                           quantizer_statistics_sha256=digest(statistics),
                           quantizer_calls=len(mode.records))
                mode.records.clear()
                report["runs"].append(run)
                save_report(report_path, report)
                storage_check(args.output, args.storage_mib * 1024**2)
                print(json.dumps(dict(steps=steps, seed=seed, status="complete", arrays=filename)), flush=True)
        report.update(status="complete",
                      cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
        save_report(report_path, report)
        report["payload_bytes"] = sum(path.stat().st_size for path in args.output.iterdir()
                                      if path.is_file() and path.name != "report.json")
        save_report(report_path, report)
        storage_check(args.output, args.storage_mib * 1024**2)
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        save_report(report_path, report)
        raise


if __name__ == "__main__":
    main()
