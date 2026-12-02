#!/usr/bin/env python3
"""Screen a posterior output-window gate on immutable native video samples.

Products are FP64 diagnostic oracles. Proposed runtime decisions use input
residual norms, prepared weight norms and already-computed low output norms.
No device arithmetic certificate, full-model quality or energy is established.
"""

import argparse
import hashlib
import json
from math import ceil
from pathlib import Path

from huggingface_hub import hf_hub_download
import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as functional

from activation_pilot import ROOT, digest, revision, write_json
from posterior_activation_gate import observe, prepare_norms, source_error_norms
from probe_temporal_weight_guard import quantized_weights
from report_winograd import write_table
from temporal_source_screen import encode_source


TOLERANCES = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)


def row_norm(values):
    return torch.linalg.vector_norm(values.double(), dim=1)


def relative_error(high, low):
    absolute = row_norm(high - low)
    denominator = row_norm(high)
    return torch.where(
        denominator > 0,
        absolute / denominator,
        torch.where(absolute == 0, 0.0, torch.inf),
    )


def temporal_rows(values):
    """Four temporal planes -> two direct three-tap output-row inputs."""
    return (
        torch.stack((values[:3], values[1:]))
        .permute(0, 2, 1, 3)
        .flatten(2)
        .flatten(0, 1)
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument(
        "--max-calls", type=int, default=0, help="0 uses all captured paired calls"
    )
    parser.add_argument("--spectral-oracle", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.max_calls < 0:
        parser.error("nonnegative call limit required")
    torch.set_num_threads(4)
    capture_path = args.capture / "report.json"
    capture = json.loads(capture_path.read_text())
    if capture["status"] != "complete" or not capture["capture_matches_native"]:
        raise ValueError("complete unchanged native capture required")
    if revision(ROOT)["dirty"]:
        raise ValueError("commit source before recording a research campaign")
    checkpoint = capture["checkpoint"]
    path = Path(
        hf_hub_download(
            checkpoint["repository"],
            "vae/diffusion_pytorch_model.safetensors",
            revision=checkpoint["revision"],
            local_files_only=True,
        )
    )
    if (
        digest(path)
        != checkpoint["files_sha256"]["vae/diffusion_pytorch_model.safetensors"]
    ):
        raise ValueError("pinned receiving weights changed")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": 1,
        "kind": "posterior-activation-precision-window-screen",
        "status": "running",
        "experiments": revision(ROOT),
        "torch": torch.__version__,
        "device": "cpu",
        "capture_sha256": digest(capture_path),
        "checkpoint": checkpoint,
        "source_sha256": {
            name: digest(ROOT / "scripts" / name)
            for name in (
                "probe_activation_refinement.py",
                "posterior_activation_gate.py",
                "temporal_source_screen.py",
                "probe_temporal_weight_guard.py",
                "winograd_input_encoding.py",
                "activation_pilot.py",
            )
        },
        "settings": {
            "source_bits": 8,
            "weight_bits": 7,
            "source_K": 256,
            "high_K": 128,
            "N": 128,
            "max_calls": args.max_calls,
            "spectral_oracle": args.spectral_oracle,
            "tolerances": list(TOLERANCES),
            "bound_domain": "FP64 evaluation of real-product inequalities, not outward-rounded hardware certification",
            "weight_reference": "identical fixed W7 codes/scales for A8 and BF16 input paths",
        },
        "rows": [],
        "evidence": [],
        "prepared_norms": [],
        "limitations": [
            "Low-first selective refinement and norm bounds are established prior art; no novelty claim",
            "FP64 matrix products are validation oracles, not additional runtime decision work",
            "FP32/device rounding is not included in this initial real-arithmetic bound",
            "Only native paired samples are used; no full-layer prevalence or changed full-network trajectory",
            "Pixel/task quality and total inference energy require complete-network comparisons",
            "INT8 K256/N128 is a proposed mode; confirmed FP8 capability does not establish INT8 support",
            "Raw BF16 source preservation, code conversion, compaction, mode switching and data traffic are unpriced",
            "An output window is charged as up to128 columns; no per-neuron-FLOP proxy is used",
            "Weight quantization error is excluded because high/low references share the same W7 coefficients",
        ],
    }
    calls = [
        (index, call) for index, call in enumerate(capture["calls"]) if "arrays" in call
    ]
    if args.max_calls:
        calls = calls[: args.max_calls]
    if not calls:
        raise ValueError("native paired operand samples required")
    prepared = {}
    with safe_open(path, framework="pt", device="cpu") as archive:
        for index, call in calls:
            layer = call["layer"]
            if layer not in prepared:
                weight = (
                    archive.get_tensor(f"decoder.{layer}.weight").bfloat16().float()
                )
                if weight.shape[-3:] != (3, 3, 3):
                    raise ValueError(
                        "three temporal taps and3x3 spatial kernel required"
                    )
                values = weight.permute(2, 3, 4, 1, 0).reshape(3, -1, weight.shape[0])
                codes, exponent = quantized_weights(values, 7)
                dequant = torch.ldexp(
                    codes.reshape(3, -1, 256, codes.shape[-1]).double(),
                    exponent[None, :, None, :],
                ).flatten(0, 2)
                windows = []
                for start in range(0, dequant.shape[-1], 128):
                    matrix = dequant[:, start : start + 128].contiguous()
                    norms = prepare_norms(matrix, spectral_oracle=args.spectral_oracle)
                    windows.append((matrix, norms))
                    report["prepared_norms"].append(
                        {
                            "layer": layer,
                            "first_output": start,
                            "weight_shape": list(matrix.shape),
                            "norms": norms,
                            "weight_dequant_sha256": hashlib.sha256(
                                matrix.numpy().tobytes()
                            ).hexdigest(),
                        }
                    )
                prepared[layer] = (values.shape[1], windows)
            original_k, windows = prepared[layer]
            source_path = args.capture / call["arrays"]
            if digest(source_path) != call["arrays_sha256"]:
                raise ValueError("native source array changed")
            with np.load(source_path, allow_pickle=False) as data:
                source = torch.from_numpy(data["source"].copy()).bfloat16()
            channels = call["input_shape"][1]
            source = (
                source.reshape(*source.shape[:-1], channels, 3, 3)
                .permute(0, 1, 2, 4, 5, 3)
                .flatten(-3)
            )
            for pair, frames in enumerate(source):
                q, e = encode_source(frames, 8)
                raw = functional.pad(
                    frames.double(), (0, q.shape[-1] - frames.shape[-1])
                )
                reconstructed = torch.ldexp(
                    q.reshape(4, q.shape[1], -1, 256).double(), e[..., None]
                ).flatten(-2)
                frame_errors = source_error_norms(
                    raw.flatten(0, 1), reconstructed.flatten(0, 1)
                ).reshape(4, -1)
                error_norm = (
                    torch.stack(
                        (
                            frame_errors[:3].square().sum(0),
                            frame_errors[1:].square().sum(0),
                        )
                    )
                    .sqrt()
                    .flatten()
                )
                high_rows, low_rows = temporal_rows(raw), temporal_rows(reconstructed)
                evidence = {
                    "source_codes": q.numpy(),
                    "source_exponents": e.numpy(),
                    "input_error_norms": error_norm.numpy(),
                }
                for window_index, (matrix, norms) in enumerate(windows):
                    high, low = high_rows @ matrix, low_rows @ matrix
                    actual = relative_error(high, low)
                    evidence[f"window{window_index}_high"] = high.numpy()
                    evidence[f"window{window_index}_low"] = low.numpy()
                    evidence[f"window{window_index}_true_relative"] = actual.numpy()
                    for mode, norm in norms.items():
                        bound = observe(error_norm, norm, low)
                        evidence[f"window{window_index}_{mode}_bound"] = (
                            bound.relative.numpy()
                        )
                        true_absolute = row_norm(high - low)
                        if (
                            true_absolute
                            > bound.absolute + 1e-11 * row_norm(high).clamp_min(1e-300)
                        ).any():
                            raise ValueError(
                                "numerical reference violates proposed bound"
                            )
                        masks = []
                        for tolerance in TOLERANCES:
                            accepted = bound.relative <= tolerance
                            if (accepted & (actual > tolerance * (1 + 1e-10))).any():
                                raise ValueError(
                                    "accepted row violates local tolerance"
                                )
                            masks.append(accepted.numpy())
                            rows = len(high_rows)
                            high_vectors = rows * 3 * ceil(original_k / 128)
                            low_vectors = rows * 3 * ceil(original_k / 256)
                            repeated = (
                                int((~accepted).sum()) * 3 * ceil(original_k / 128)
                            )
                            oracle_repeated = (
                                int((actual > tolerance).sum())
                                * 3
                                * ceil(original_k / 128)
                            )
                            report["rows"].append(
                                {
                                    "call": index,
                                    "layer": layer,
                                    "pair": pair,
                                    "window": window_index,
                                    "actual_outputs": matrix.shape[1],
                                    "policy": mode,
                                    "tolerance": tolerance,
                                    "rows": rows,
                                    "accepted_rows": int(accepted.sum()),
                                    "oracle_accepted_rows": int(
                                        (actual <= tolerance).sum()
                                    ),
                                    "uniform_high_vectors": high_vectors,
                                    "uniform_low_vectors": low_vectors,
                                    "adaptive_vectors": low_vectors + repeated,
                                    "oracle_vectors": low_vectors + oracle_repeated,
                                    "source_residual_value_visits_shared_across_N": raw.numel(),
                                    "output_norm_value_visits": low.numel(),
                                    "raw_source_hold_bytes_for_sample": raw.numel() * 2,
                                    "low_result_hold_bytes_for_window": low.numel() * 4,
                                    "uniform_low_violating_rows": int(
                                        (actual > tolerance).sum()
                                    ),
                                    "maximum_true_relative_error": (
                                        float(actual.max())
                                        if torch.isfinite(actual).all()
                                        else None
                                    ),
                                }
                            )
                        evidence[f"window{window_index}_{mode}_accepted"] = np.stack(
                            masks
                        )
                output = args.output / f"call{index:04d}-pair{pair}.npz"
                np.savez_compressed(output, **evidence)
                report["evidence"].append(
                    {
                        "call": index,
                        "pair": pair,
                        "layer": layer,
                        "file": output.name,
                        "sha256": digest(output),
                    }
                )
                write_json(args.output / "report.json", report)
            print(index, layer, f"{len(windows)} output windows", flush=True)
    report["status"] = "complete"
    write_json(args.output / "report.json", report)
    write_table(args.output / "policies.csv", report["rows"])
    print(
        "complete", len(report["rows"]), "policy/window/tolerance records", flush=True
    )


if __name__ == "__main__":
    main()
