#!/usr/bin/env python3
"""Replay bounded output encoding on real, explicitly generated K-block sums.

CPU-only SANA input-convolution probe. This is not full-model quality, a native
integer benchmark, or a target hardware timing measurement.
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as functional

from activation_pilot import ROOT, digest, revision, write_json
from modern_models import SANA
from report_winograd import scalar_metrics
from speculative_output_quantization import Timing, encode, exponent, simulate


def quantize_rows(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent per-row POT INT8 representation; no calibration."""
    flat = values.reshape(-1, values.shape[-1])
    scales = [exponent(row) for row in flat]
    codes = torch.stack([encode(row, e) for row, e in zip(flat, scales, strict=True)])
    return codes.reshape(values.shape), torch.tensor(scales, dtype=torch.int32).reshape(values.shape[:-1])


def partials(source: torch.Tensor, weight: torch.Tensor, block: int) -> tuple[torch.Tensor, dict]:
    """Return FP32-scaled [batch,K-group,M,N] sums from exact integer dots.

    Operand scales are row/K for source and column/K for weights. im2col
    padding is zero. No bias/activation is included at the compression boundary.
    Only one physical output window is supported.
    """
    if (source.dtype != torch.float32 or weight.dtype != torch.float32
            or source.ndim != 4 or weight.ndim != 4 or weight.shape[2:] != (3, 3)
            or source.shape[1] != weight.shape[1] or not 1 <= weight.shape[0] <= 128
            or block not in (128, 256)):
        raise ValueError("FP32 dense 3x3 convolution, K128/256 and one N128 window required")
    lowered = functional.unfold(source, kernel_size=3, padding=1).transpose(1, 2).contiguous()
    original_k = lowered.shape[-1]
    padded = functional.pad(lowered, (0, (-original_k) % block))
    groups = padded.shape[-1] // block
    lhs, lhs_exp = quantize_rows(padded.reshape(*padded.shape[:2], groups, block))
    padded_weights = functional.pad(weight.flatten(1), (0, (-original_k) % block))
    rhs, rhs_exp = quantize_rows(padded_weights.reshape(weight.shape[0], groups, block))
    outputs = []
    for group in range(groups):
        integer = lhs[:, :, group].to(torch.int32) @ rhs[:, group].to(torch.int32).T
        if (integer.abs() > 127**2 * block).any():
            raise ValueError("partial sum exceeded the declared integer bound")
        outputs.append(torch.ldexp(integer.float(), lhs_exp[:, :, group, None] + rhs_exp[None, :, group]))
    result = torch.stack(outputs, dim=1)
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite scaled partial")
    return result, {"K": block, "N_capacity": 128, "actual_outputs": weight.shape[0],
                    "original_reduction": original_k, "padded_reduction": padded.shape[-1],
                    "source_scale_shape": list(lhs_exp.shape),
                    "weight_scale_shape": list(rhs_exp.shape),
                    "source_exponents": lhs_exp.tolist(), "weight_exponents": rhs_exp.tolist()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--block", type=int, choices=(128, 256), default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("positive count required")
    torch.set_num_threads(4)
    capture = json.loads((args.inputs / "inputs.json").read_text())
    arrays = args.inputs / "inputs.npz"
    if capture["status"] != "complete" or digest(arrays) != capture["arrays_sha256"]:
        raise ValueError("complete unchanged capture required")
    with np.load(arrays, allow_pickle=False) as data:
        source = torch.from_numpy(data["inputs"][:args.count].copy()).float()
    if len(source) != args.count:
        raise ValueError("requested more inputs than preserved")
    checkpoint = Path(hf_hub_download(SANA[0], "vae/diffusion_pytorch_model.safetensors", revision=SANA[1]))
    with safe_open(checkpoint, framework="pt", device="cpu") as data:
        weight = data.get_tensor("decoder.conv_in.weight")[:128].float()
    args.output.mkdir(parents=True, exist_ok=False)
    blocks, metadata = partials(source, weight, args.block)
    vectors = blocks.reshape(-1, blocks.shape[-1]).contiguous()
    streams = [f"input{batch}:K{group}" for batch in range(blocks.shape[0])
               for group in range(blocks.shape[1]) for _ in range(blocks.shape[2])]
    baseline, canonical = simulate(vectors, streams, speculative=False)
    scale = torch.tensor([r["actual"] for r in canonical["records"]], dtype=torch.int32)
    reconstructed = torch.ldexp(baseline.float(), scale[:, None]).reshape_as(blocks)
    operand_reference = blocks.sum(1)
    output_compressed = reconstructed.sum(1)
    original = functional.conv2d(source, weight, padding=1).flatten(2).transpose(1, 2)
    evidence = args.output / "partial-vectors.npz"
    np.savez_compressed(evidence, partials=blocks.numpy(), encoded=baseline.numpy(),
                        exponents=scale.numpy(), operand_output=operand_reference.numpy(),
                        compressed_output=output_compressed.numpy(), original_output=original.numpy())
    report = {
        "schema": 1, "status": "running", "experiments": revision(ROOT),
        "torch": torch.__version__, "device": "cpu", "capture": capture,
        "input_sha256": digest(arrays), "checkpoint": {"repository": SANA[0],
            "revision": SANA[1], "weight_file_sha256": digest(checkpoint)},
        "source_sha256": {name: digest(ROOT / "scripts" / name) for name in (
            "probe_output_quantization.py", "speculative_output_quantization.py")},
        "ordering": "input, K-group, raster M; state resets per input/K-group",
        "scope": "first 128 output channels of SANA decoder.conv_in; no bias or activation",
        "partial_shape": list(blocks.shape), "operand_encoding": metadata,
        "arrays": str(evidence), "arrays_sha256": digest(evidence),
        "compressed_vs_operand": scalar_metrics(output_compressed.numpy(), operand_reference.numpy()),
        "operand_vs_original": scalar_metrics(operand_reference.numpy(), original.numpy()),
        "cases": [], "limitations": [
            "Reuses captured latents; not independent task-quality validation",
            "Only one convolution/output prefix is evaluated; no full decoder run",
            "INT8 input mode and all supplied cycle parameters are proposed assumptions",
            "FP32 scaled partials differ from raw integer-accumulator encoding",
            "Source/weight quantization and output compression are separate errors",
            "Absolute payload excludes metadata, queue codes, ports and circuit costs",
            "Oracle computes actual bins for validation; predictor cannot access them before retirement",
            "All event-policy outputs must equal the canonical current-max encoded output",
            "No energy or accelerator speedup is measured",
        ],
    }
    for cadence in (1, 2):
        for capacity in (8, 16, 32):
            timing = Timing(cadence=cadence, raw_capacity=capacity)
            _, baseline_report = simulate(vectors, streams, timing, speculative=False)
            for guard in (1, 2, 4, 7):
                timing = Timing(cadence=cadence, raw_capacity=capacity, guard_latency=guard)
                encoded, current = simulate(vectors, streams, timing)
                if not torch.equal(encoded, baseline):
                    raise ValueError("speculative output differs from current-max baseline")
                current["baseline_last_retirement_cycle"] = baseline_report["last_retirement_cycle"]
                current["baseline_stall_cycles"] = baseline_report["stall_cycles"]
                current["baseline_peak_raw_vectors"] = baseline_report["peak_raw_vectors"]
                current["baseline_identical"] = True
                report["cases"].append(current)
                write_json(args.output / "report.json", report)
                print(f"cadence={cadence} capacity={capacity} guard={guard}: "
                      f"hits={current['hits']}/{current['vectors']} "
                      f"cycles={current['last_retirement_cycle']}/"
                      f"{baseline_report['last_retirement_cycle']}", flush=True)
    report["status"] = "complete"
    write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
