#!/usr/bin/env python3
"""Screen exact affine F2 against the existing direct/four/five union.

Uses preserved native samples and immutable receiving weights. This is a
representability/work screen, not an actual compacted hardware schedule.
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
import numpy as np
from safetensors import safe_open
import torch

from activation_pilot import ROOT, digest, revision, write_json
from affine_temporal import exact_fp32_mask, plan, prepare_weights
from exact_temporal_winograd import prepare as prepare_four
from probe_temporal_weight_guard import quantized_weights
from report_winograd import write_table
from temporal_source_screen import encode_source
from two_tap_temporal import prepare as prepare_five, source_plan


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--wider-aligned-source",
        action="store_true",
        help="admit wider originals only with exact FP32 intermediate bounds",
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    capture_path = args.capture / "report.json"
    capture = json.loads(capture_path.read_text())
    if capture["status"] != "complete" or not capture["capture_matches_native"]:
        raise ValueError("unchanged complete native capture required")
    checkpoint = capture["checkpoint"]
    weight_path = Path(
        hf_hub_download(
            checkpoint["repository"],
            "vae/diffusion_pytorch_model.safetensors",
            revision=checkpoint["revision"],
            local_files_only=True,
        )
    )
    if (
        digest(weight_path)
        != checkpoint["files_sha256"]["vae/diffusion_pytorch_model.safetensors"]
    ):
        raise ValueError("pinned receiving weights differ")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": 3,
        "kind": "affine-temporal-representability-screen",
        "status": "running",
        "experiments": revision(ROOT),
        "torch": torch.__version__,
        "device": "cpu",
        "capture_sha256": digest(capture_path),
        "checkpoint": checkpoint,
        "source_sha256": {
            name: digest(ROOT / "scripts" / name)
            for name in (
                "probe_affine_temporal.py",
                "affine_temporal.py",
                "temporal_source_screen.py",
                "exact_temporal_winograd.py",
                "two_tap_temporal.py",
                "probe_temporal_weight_guard.py",
                "winograd_input_encoding.py",
                "activation_pilot.py",
            )
        },
        "settings": {
            "source_bits": 8,
            "weight_bits": 7,
            "K": 256,
            "N": 128,
            "k_order": "tap-major",
            "wider_aligned_source": args.wider_aligned_source,
            "comparison": "minimum issued vectors over identical-code-reusing direct, ordinary four and five",
        },
        "rows": [],
        "evidence": [],
        "limitations": [
            "Affine correction and its Winograd hardware application are existing technical prior art",
            "Each correction requires a prepared weight-sum vector and scalar-times-vector update; these are not free",
            "Extra transformed-weight loading, output traffic, compaction, banking and setup remain unpriced",
            "Current-scale alignment must preserve source INT8 values; no rounding or clipping is introduced",
            "Only paired native samples are screened; no changed full-network trajectory or hardware energy result",
            "Input reductions inspect the current bounded K group and can be shared across N windows; per-window work fields are reference counts, not measured repeated hardware passes",
            "Affine weight recoding uses prepared per-column offsets plus dynamic transformed-input sums; all correction vectors remain priced",
            "Wider alignment uses sufficient input/weight bounds for exact FP32 intermediate integers, with no product oracle in the guard",
            "No receiving GEMM chooses a mode",
        ],
    }
    target = args.output / "report.json"
    calls = [
        (index, call) for index, call in enumerate(capture["calls"]) if "arrays" in call
    ]
    with safe_open(weight_path, framework="pt", device="cpu") as archive:
        prepared = {}
        for index, call in calls:
            name = call["layer"]
            if name not in prepared:
                weight = archive.get_tensor(f"decoder.{name}.weight").bfloat16().float()
                if weight.shape[-3:] != (3, 3, 3):
                    raise ValueError("dense3x3x3 receiving layer required")
                temporal = weight.permute(2, 3, 4, 1, 0).reshape(3, -1, weight.shape[0])
                q, e = quantized_weights(temporal, 7)
                windows = []
                for first in range(0, weight.shape[0], 128):
                    four = prepare_four(
                        q[:, :, first : first + 128], e[:, first : first + 128]
                    )
                    five = prepare_five(
                        q[:, :, first : first + 128], e[:, first : first + 128]
                    )
                    affine = prepare_weights(
                        q[:, :, first : first + 128], e[:, first : first + 128]
                    )
                    windows.append((four.eligible, five.eligible, affine))
                prepared[name] = windows
            source_path = args.capture / call["arrays"]
            if digest(source_path) != call["arrays_sha256"]:
                raise ValueError("source sample changed")
            with np.load(source_path, allow_pickle=False) as data:
                source = torch.from_numpy(data["source"].copy()).bfloat16()
            channels = call["input_shape"][1]
            source = (
                source.reshape(*source.shape[:-1], channels, 3, 3)
                .permute(0, 1, 2, 4, 5, 3)
                .flatten(-3)
            )
            saved = {}
            for pair, values in enumerate(source):
                q, e = encode_source(values, 8)
                strict_plans = {
                    mode: plan(q, e, mode=mode) for mode in ("sum-only", "all-planes")
                }
                plans = (
                    {
                        mode: plan(q, e, mode=mode, require_original_int8=False)
                        for mode in strict_plans
                    }
                    if args.wider_aligned_source
                    else strict_plans
                )
                five = source_plan(q, e)
                direct = five[5]
                ordinary = plans["sum-only"].ordinary_eligible
                ordinary_core = (
                    (
                        plans["sum-only"].transformed
                        + plans["sum-only"].offsets[..., None]
                    )
                    .ne(0)
                    .any(-1)
                    .sum(0)
                )
                saved[f"pair{pair}-codes"] = q.numpy()
                saved[f"pair{pair}-exponents"] = e.numpy()
                saved[f"pair{pair}-direct-vectors"] = direct.numpy()
                for window, (four_weights, five_weights, affine_weights) in enumerate(
                    prepared[name]
                ):
                    four_allowed = ordinary & four_weights[None]
                    five_allowed = five[4] & five_weights[None]
                    ordinary_work = torch.where(four_allowed, ordinary_core, direct)
                    five_work = torch.where(five_allowed, five[6], direct)
                    baseline = torch.minimum(
                        direct, torch.minimum(ordinary_work, five_work)
                    )
                    prefix = f"pair{pair}-window{window}"
                    saved[prefix + "-union-vectors"] = baseline.numpy()
                    saved[prefix + "-weight-offsets"] = affine_weights.offsets.numpy()
                    saved[prefix + "-weight-sums"] = affine_weights.sums.numpy()
                    saved[prefix + "-weight-eligible"] = affine_weights.eligible.numpy()
                    saved[prefix + "-weight-ordinary-eligible"] = four_weights.numpy()
                    for mode, current in plans.items():
                        previous = strict_plans[mode]
                        source_selected = (
                            previous.eligible
                            & four_weights[None]
                            & (previous.core_vectors < baseline)
                        )
                        source_work = torch.where(
                            source_selected, previous.core_vectors, baseline
                        )
                        for weight_mode in ("original-weights", "affine-weights"):
                            shifted = weight_mode == "affine-weights"
                            allowed_weights = (
                                affine_weights.eligible if shifted else four_weights
                            )
                            admissible = current.eligible
                            if args.wider_aligned_source:
                                admissible = admissible & (
                                    (current.aligned_maxima.amax(0) <= 127)
                                    | exact_fp32_mask(current, affine_weights)
                                )
                            selected = (
                                admissible
                                & allowed_weights[None]
                                & (current.core_vectors < baseline)
                            )
                            strict_selected = (
                                previous.eligible
                                & allowed_weights[None]
                                & (previous.core_vectors < baseline)
                            )
                            strict_work = torch.where(
                                strict_selected, previous.core_vectors, baseline
                            )
                            work = torch.where(selected, current.core_vectors, baseline)
                            corrections = torch.where(
                                selected, current.correction_vectors, 0
                            )
                            weight_corrections = torch.zeros_like(corrections)
                            if shifted:
                                original_sum = (
                                    current.transformed + current.offsets[..., None]
                                ).sum(-1)
                                needed = (
                                    original_sum.ne(0)
                                    & affine_weights.offsets.ne(0).any(-1)[:, None]
                                )
                                weight_corrections = torch.where(
                                    selected, needed.sum(0), 0
                                )
                            outputs = min(128, call["output_shape"][1] - window * 128)
                            row = {
                                "call": index,
                                "pair": pair,
                                "layer": name,
                                "window": window,
                                "mode": mode,
                                "weight_mode": weight_mode,
                                "row_k_groups": selected.numel(),
                                "additional_affine_rows": int(selected.sum()),
                                "direct_reuse_vectors": int(direct.sum()),
                                "ordinary_four_vectors": int(ordinary_work.sum()),
                                "five_vectors": int(five_work.sum()),
                                "strong_union_vectors": int(baseline.sum()),
                                "source_affine_vectors": int(source_work.sum()),
                                "affine_union_vectors": int(work.sum()),
                                "saved_vectors": int((baseline - work).sum()),
                                "incremental_saved_over_source_affine": int(
                                    (source_work - work).sum()
                                ),
                                "strict_joint_affine_vectors": int(strict_work.sum()),
                                "incremental_saved_over_strict_joint": int(
                                    (strict_work - work).sum()
                                ),
                                "correction_vector_updates": int(corrections.sum()),
                                "weight_correction_vector_updates": int(
                                    weight_corrections.sum()
                                ),
                                "correction_scalar_multiplies": int(
                                    (corrections + weight_corrections).sum()
                                )
                                * outputs,
                                "prepared_weight_sum_capacity_bytes": 4
                                * len(four_weights)
                                * outputs
                                * 4,
                                "prepared_weight_offset_capacity_bytes": (
                                    4 * len(four_weights) * outputs * 2
                                    if shifted
                                    else 0
                                ),
                                "source_sum_reduction_values_per_window": (
                                    current.transformed.numel() if shifted else 0
                                ),
                                "reference_source_minmax_values_per_window": current.transformed.numel(),
                                "extra_candidate_gemms": 0,
                            }
                            report["rows"].append(row)
                            tag = prefix + "-" + mode + "-" + weight_mode
                            saved[tag + "-selected"] = selected.numpy()
                            saved[tag + "-numerically-admissible"] = admissible.numpy()
                            saved[tag + "-aligned-maxima"] = (
                                current.aligned_maxima.numpy()
                            )
                            saved[tag + "-offsets"] = current.offsets.numpy()
                            saved[tag + "-core-vectors"] = current.core_vectors.numpy()
                            saved[tag + "-correction-vectors"] = (
                                current.correction_vectors.numpy()
                            )
                            saved[tag + "-weight-correction-vectors"] = (
                                weight_corrections.numpy()
                            )
            path = args.output / f"call-{index:04d}.npz"
            np.savez_compressed(path, **saved)
            report["evidence"].append(
                {
                    "call": index,
                    "layer": name,
                    "arrays": str(path.resolve().relative_to(ROOT)),
                    "arrays_sha256": digest(path),
                }
            )
            write_json(target, report)
            print(index, name, "preserved", flush=True)
    report["status"] = "complete"
    write_json(target, report)
    write_table(args.output / "rows.csv", report["rows"])


if __name__ == "__main__":
    main()
