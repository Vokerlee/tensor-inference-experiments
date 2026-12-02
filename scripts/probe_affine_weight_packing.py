#!/usr/bin/env python3
"""Screen conditional bank-preserving affine layouts on pinned local weights.

This static screen measures necessary coefficient legality, not runtime source
eligibility, network quality, physical traffic, target cycles or energy.
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
import numpy as np
from safetensors import safe_open
import torch

from activation_pilot import ROOT, digest, revision, write_json
from affine_weight_packing import (
    bank_preserving_order,
    column_eligibility,
    ideal_union_cost,
    optimal_union_order,
    window_eligibility,
)
from probe_temporal_weight_guard import quantized_weights
from report_winograd import write_table


SOURCES = (
    "probe_affine_weight_packing.py",
    "affine_weight_packing.py",
    "probe_temporal_weight_guard.py",
    "winograd_input_encoding.py",
    "activation_pilot.py",
)


def decoder_temporal_values(weight):
    """Match complete BF16 decoder preparation and tap-major physical K."""
    if weight.ndim != 5 or weight.shape[-3:] != (3, 3, 3):
        raise ValueError("dense 3x3x3 decoder weights required")
    return (
        weight.bfloat16().float().permute(2, 3, 4, 1, 0).reshape(3, -1, weight.shape[0])
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--block", type=int, choices=(128, 256), default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    capture_path = args.capture / "report.json"
    capture = json.loads(capture_path.read_text())
    if capture.get("status") != "complete" or not capture.get("capture_matches_native"):
        raise ValueError(
            "complete native capture required for pinned coefficient identity"
        )
    source = revision(ROOT)
    if source["dirty"]:
        raise ValueError("commit source before recording a canonical campaign")
    checkpoint = capture["checkpoint"]
    filename = "vae/diffusion_pytorch_model.safetensors"
    weight_path = Path(
        hf_hub_download(
            checkpoint["repository"],
            filename,
            revision=checkpoint["revision"],
            local_files_only=True,
        )
    )
    if digest(weight_path) != checkpoint["files_sha256"][filename]:
        raise ValueError("pinned decoder coefficient file changed")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": 1,
        "kind": "static-bank-preserving-affine-weight-packing",
        "status": "running",
        "experiments": source,
        "capture_sha256": digest(capture_path),
        "checkpoint": checkpoint,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "source_sha256": {name: digest(ROOT / "scripts" / name) for name in SOURCES},
        "settings": {
            "K": args.block,
            "N": 128,
            "weight_bits": [7, 8],
            "k_order": "tap-major",
            "weight_source_dtype": "bfloat16",
            "output_bank_mapping": "original_column modulo128; independent bank addresses",
        },
        "rows": [],
        "evidence": [],
        "limitations": [
            "Conditional output bank assignment n modulo128 with independent bank addresses",
            "Per-K map requires scatter before ordered cross-K accumulation; not a network channel permutation",
            "Dummy lanes of a partial N window require masked stores",
            "Static coefficient legality only; current source legality and numerical guards are unmeasured",
            "4/5/6 ideal counts exclude source-zero reuse and assume source-side legality",
            "Affine-first ordering can worsen five-product eligibility; both mixed-path costs are recorded",
            "Map storage is charged; transformed coefficients, scale routing and output address costs remain unmeasured",
            "No latency, energy, full-network numerical quality or novelty established",
        ],
    }
    with safe_open(weight_path, framework="pt", device="cpu") as archive:
        names = [
            name
            for name in archive.keys()
            if name.startswith("decoder.")
            and name.endswith(".weight")
            and len(archive.get_slice(name).get_shape()) == 5
            and archive.get_slice(name).get_shape()[-3:] == [3, 3, 3]
        ]
        if not names:
            raise ValueError("no dense decoder 3x3x3 weight tensors found")
        for index, name in enumerate(names):
            weight = archive.get_tensor(name).float()
            outputs, channels = weight.shape[:2]
            values = decoder_temporal_values(weight)
            arrays = {}
            for bits in (7, 8):
                codes, exponents = quantized_weights(values, bits, args.block)
                codes = codes.numpy()
                flags = column_eligibility(codes, args.block)
                permutation = bank_preserving_order(flags.affine)
                groups, windows, lanes = permutation.shape
                original = np.broadcast_to(
                    np.arange(windows * lanes).reshape(1, windows, lanes),
                    permutation.shape,
                )
                if not np.all(permutation % lanes == np.arange(lanes)):
                    raise ValueError("output bank assignment changed")
                descriptor_type = np.uint16 if windows * lanes <= 65536 else np.uint32
                permutation = permutation.astype(descriptor_type)
                old_cost = ideal_union_cost(flags, original)
                new_cost = ideal_union_cost(flags, permutation)
                optimal = optimal_union_order(flags).astype(descriptor_type)
                optimal_cost = ideal_union_cost(flags, optimal)
                if optimal_cost.sum() > min(old_cost.sum(), new_cost.sum()):
                    raise ValueError(
                        "optimal static union layout lost to a feasible layout"
                    )
                report["rows"].append(
                    {
                        "layer": name,
                        "weight_shape": list(weight.shape),
                        "bits": bits,
                        "k_groups": groups,
                        "n_windows": windows,
                        "output_columns": outputs,
                        "eligible_columns": int(flags.affine.sum()),
                        "total_columns": flags.affine.size,
                        "original_affine_windows": int(
                            window_eligibility(flags.affine, original).sum()
                        ),
                        "packed_affine_windows": int(
                            window_eligibility(flags.affine, permutation).sum()
                        ),
                        "original_five_windows": int(
                            window_eligibility(flags.five, original).sum()
                        ),
                        "packed_five_windows": int(
                            window_eligibility(flags.five, permutation).sum()
                        ),
                        "ideal_original_union_vectors_per_paired_row": int(
                            old_cost.sum()
                        ),
                        "ideal_packed_union_vectors_per_paired_row": int(
                            new_cost.sum()
                        ),
                        "optimal_union_affine_windows": int(
                            window_eligibility(flags.affine, optimal).sum()
                        ),
                        "optimal_union_five_windows": int(
                            window_eligibility(flags.five, optimal).sum()
                        ),
                        "ideal_optimal_union_vectors_per_paired_row": int(
                            optimal_cost.sum()
                        ),
                        "permutation_descriptor_bytes": permutation.nbytes,
                        "permutation_descriptor_bits": np.dtype(
                            descriptor_type
                        ).itemsize
                        * 8,
                        "original_three_tap_code_payload_bytes": codes.nbytes,
                    }
                )
                prefix = f"w{bits}_"
                arrays.update(
                    {
                        prefix + "codes": codes,
                        prefix + "exponents": exponents.numpy(),
                        prefix + "affine_columns": flags.affine,
                        prefix + "ordinary_four_columns": flags.ordinary_four,
                        prefix + "five_columns": flags.five,
                        prefix + "permutation": permutation,
                        prefix + "original_score": old_cost,
                        prefix + "packed_score": new_cost,
                        prefix + "optimal_union_permutation": optimal,
                        prefix + "optimal_union_score": optimal_cost,
                    }
                )
            evidence = args.output / f"layer{index:03d}.npz"
            np.savez_compressed(evidence, **arrays)
            report["evidence"].append(
                {"layer": name, "file": evidence.name, "sha256": digest(evidence)}
            )
            write_json(args.output / "report.json", report)
            print(name, "complete", flush=True)
    report["status"] = "complete"
    write_json(args.output / "report.json", report)
    write_table(args.output / "layers.csv", report["rows"])
    for bits in (7, 8):
        rows = [row for row in report["rows"] if row["bits"] == bits]
        print(
            f"W{bits}",
            {
                key: sum(row[key] for row in rows)
                for key in (
                    "original_affine_windows",
                    "packed_affine_windows",
                    "ideal_original_union_vectors_per_paired_row",
                    "ideal_packed_union_vectors_per_paired_row",
                    "ideal_optimal_union_vectors_per_paired_row",
                    "permutation_descriptor_bytes",
                )
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
