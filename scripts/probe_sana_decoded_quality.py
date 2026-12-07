"""Decode byte-checked SANA trajectories after releasing the denoiser.

Fixed A8/A9/mean controls, not a new AUTO policy. All old current-trajectory
identities and metrics must match before native VAE decoding. Retain latents
and raw/pixel reference only in memory; write statistics, never tensor/image
archives. One prompt is not a semantic or population-quality benchmark.
"""

import argparse
import gc
import json
from pathlib import Path
import resource

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import local_checkpoint, save_report, source_provenance
from modern_models import SANA
from probe_bounded_ltx_refinement import metrics
from probe_sana_ragged_mean import MODES
from probe_sana_ragged_trajectory import (
    SOURCES as TRAJECTORY_SOURCES,
    host,
    native_sample_gate,
    replacement_projections,
    trajectory,
)
from ragged_affine_projection import prepare_weights
from sana_component_pipeline import load_pipeline
from sana_native_decode import comparison, decode, load_decoder_pipeline
from sana_projection_capture import PINNED_FILES

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODES = ("a8", "a9", "a9-fp32-valid-mean")


def historical_variant(mode, current, expected):
    previous = next(v for v in expected["variants"] if v["mode"] == mode)
    for key in (
        "final_identity",
        "final_vs_native",
        "predictions_vs_native",
        "steps_vs_native",
    ):
        assert current[key] == previous[key], (mode, key)
    assert len(current["calls"]) == len(previous["calls"]) == 56
    for actual, old in zip(current["calls"], previous["calls"], strict=True):
        for key in (
            "block",
            "source",
            "output",
            "source_grid_sha256",
            "weight_grid_sha256",
            "offset_metadata_sha256",
        ):
            assert actual[key] == old[key], (mode, key)


@torch.inference_mode()
def collect_latents(checkpoint, capture, parent, dense, sparse, modes, report, save):
    """Keep every model/prepared-weight reference inside this function scope."""
    settings = parent["settings"]
    pipe, prompt, mask, loading = load_pipeline(checkpoint, settings)
    report["component_loading"] = loading
    assert (
        loading["installed_transformer_sha256"]
        == parent["installed_transformer_sha256"]
    )
    assert (
        loading["installed_pipeline_sha256"]
        == dense["component_loading"]["installed_pipeline_sha256"]
    )
    blocks = pipe.transformer.transformer_blocks
    gates = report["native_sample_gates"]
    with native_sample_gate(blocks, capture, parent, gates):
        native, predictions, steps = trajectory(pipe, prompt, mask, settings)
    assert len(gates) == 56
    with np.load(capture / "latent.npz", allow_pickle=False) as data:
        assert np.array_equal(native.view(np.uint32), data["latent"].view(np.uint32))
    repeat, repeat_predictions, repeat_steps = trajectory(pipe, prompt, mask, settings)
    for actual, other in zip(
        [native, *predictions, *steps],
        [repeat, *repeat_predictions, *repeat_steps],
        strict=True,
    ):
        assert np.array_equal(actual.view(np.uint32), other.view(np.uint32))
    assert (
        array_identity(native)
        == dense["native_final_identity"]
        == sparse["native_final_identity"]
    )
    assert (
        [array_identity(x) for x in predictions]
        == dense["native_prediction_identities"]
        == sparse["native_prediction_identities"]
    )
    assert (
        [array_identity(x) for x in steps]
        == dense["native_step_identities"]
        == sparse["native_step_identities"]
    )
    report.update(
        native_historical_and_repeat_bytes_match=True,
        native_final_identity=array_identity(native),
    )
    save()
    print("DECODE_NATIVE_TRAJECTORY_GATE", flush=True)
    weights = []
    for number, block in enumerate(blocks):
        original = host(block.ff.conv_point.weight[:, :, 0, 0])
        assert array_identity(original) == parent["weights"][number]["weight_identity"]
        weights.append(prepare_weights(original))
    latents = {"native": native}
    for mode in modes:
        records = []
        limit = 4 if MODES[mode][0] == 9 else None
        with replacement_projections(
            blocks, weights, mode, records, sparse_limit=limit
        ):
            final, actual_predictions, actual_steps = trajectory(
                pipe, prompt, mask, settings
            )
        current = dict(
            mode=mode,
            sparse_limit=limit,
            calls=records,
            final_identity=array_identity(final),
            final_vs_native=metrics(final, native),
            predictions_vs_native=[
                metrics(a, b)
                for a, b in zip(actual_predictions, predictions, strict=True)
            ],
            steps_vs_native=[
                metrics(a, b) for a, b in zip(actual_steps, steps, strict=True)
            ],
        )
        historical_variant(mode, current, sparse if limit else dense)
        current["all_historical_trajectory_and_call_identities_match"] = True
        report["variants"].append(current)
        latents[mode] = final
        save()
        print(
            "DECODE_LATENT_GATE",
            mode,
            current["final_vs_native"]["relative_l2"],
            flush=True,
        )
    return latents


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--dense", type=Path, required=True)
    p.add_argument("--sparse", type=Path, required=True)
    p.add_argument(
        "--modes", nargs="+", choices=DEFAULT_MODES, default=list(DEFAULT_MODES)
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    names = tuple(
        dict.fromkeys(
            (
                Path(__file__).name,
                "sana_native_decode.py",
                "cpu_sana_decoder.py",
                *TRAJECTORY_SOURCES,
            )
        )
    )
    provenance = source_provenance(ROOT, names)
    parent = json.loads((args.capture / "report.json").read_text())
    dense = json.loads(args.dense.read_text())
    sparse = json.loads(args.sparse.read_text())
    assert parent["status"] == dense["status"] == sparse["status"] == "complete"
    assert parent["read_only_capture_matches_native_bytes"]
    assert sparse["sparse_limit"] == 4
    assert (
        dense["native_matches_historical_bytes"]
        and sparse["native_matches_historical_bytes"]
    )
    assert dense["settings"] == sparse["settings"] == parent["settings"]
    assert digest(args.capture / "latent.npz") == parent["latent_arrays_sha256"]
    checkpoint = local_checkpoint(*SANA)
    for name, expected in PINNED_FILES.items():
        assert digest(checkpoint / name) == expected, name
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.5)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    report = dict(
        status="running",
        phase="denoising",
        **provenance,
        repository=SANA[0],
        revision=SANA[1],
        settings=parent["settings"],
        parent_capture_sha256=digest(args.capture / "report.json"),
        dense_evidence_sha256=digest(args.dense),
        sparse_evidence_sha256=digest(args.sparse),
        checkpoint_files_sha256=PINNED_FILES,
        modes=args.modes,
        native_sample_gates=[],
        variants=[],
        decoded=[],
        limitations=[
            "One existing prompt/seed/two-step1024 image, fixed controls; not FID/GenEval or semantic quality acceptance.",
            "Full native VAE with no tiling or resolution reduction; only last-FFN projections change upstream.",
            "No runtime decision receiving GEMM; existing extra references/metrics are offline validation.",
            "Latents/images remain in memory; no new model download, tensor/image archive or output backup.",
            "CUDA/CPU wall time, MACs and array-vector counters do not establish target chip energy or speed.",
        ],
    )

    def save():
        save_report(args.output / "report.json", report)

    save()
    try:
        latents = collect_latents(
            checkpoint, args.capture, parent, dense, sparse, args.modes, report, save
        )
        gc.collect()
        torch.cuda.empty_cache()
        remaining = torch.cuda.memory_allocated()
        if remaining > 32 * 1024**2:
            raise RuntimeError(
                "denoiser/prepared weights remain resident before decoder loading"
            )
        report.update(phase="decoding", gpu_allocated_after_denoiser_release=remaining)
        save()
        pipeline, loading = load_decoder_pipeline(checkpoint / "vae")
        report["decoder_loading"] = loading
        assert (
            loading["installed_pipeline_sha256"]
            == report["component_loading"]["installed_pipeline_sha256"]
        )
        h, w = parent["settings"]["height"], parent["settings"]["width"]
        native_raw, native_pixels, native_meta = decode(
            pipeline, latents["native"], height=h, width=w
        )
        repeat_raw, repeat_pixels, repeat_meta = decode(
            pipeline, latents["native"], height=h, width=w
        )
        assert native_meta == repeat_meta
        assert np.array_equal(native_raw.view(np.uint32), repeat_raw.view(np.uint32))
        assert np.array_equal(
            native_pixels.view(np.uint32), repeat_pixels.view(np.uint32)
        )
        del repeat_raw, repeat_pixels
        report.update(
            native_decoded_repeat_matches_words=True, native_decoded=native_meta
        )
        save()
        print("DECODE_NATIVE_VAE_GATE", native_raw.shape, flush=True)
        for mode in args.modes:
            raw, pixels, metadata = decode(pipeline, latents[mode], height=h, width=w)
            report["decoded"].append(
                dict(
                    mode=mode,
                    **metadata,
                    raw_vs_native=comparison(raw, native_raw),
                    pixels_vs_native=comparison(pixels, native_pixels, unit_range=True),
                )
            )
            save()
            print(
                "DECODE_IMAGE",
                mode,
                report["decoded"][-1]["pixels_vs_native"]["psnr_unit_range_db"],
                flush=True,
            )
            del raw, pixels
        report.update(
            status="complete",
            phase="complete",
            host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        save()
    except Exception as error:
        report.update(
            status="failed", failure=dict(type=type(error).__name__, message=str(error))
        )
        save()
        raise


if __name__ == "__main__":
    main()
