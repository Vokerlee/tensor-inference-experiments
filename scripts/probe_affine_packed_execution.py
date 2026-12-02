#!/usr/bin/env python3
"""Replay conditional bank-compatible affine layouts on native paired samples.

This evaluates a fixed weight-only layout, not activation-calibrated weights.
Complete FP32 sample outputs must equal the canonical direct encoded products.
Source-side decisions use bounded live reductions, without a product oracle.
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
import numpy as np
from safetensors import safe_open
import torch

from activation_pilot import ROOT, digest, revision, write_json
from affine_packed_execution import (
    prepare as prepare_packed,
    evaluate as evaluate_packed,
)
from affine_temporal_execution import (
    prepare as prepare_plain,
    evaluate as evaluate_plain,
)
from affine_weight_packing import (
    bank_preserving_order,
    column_eligibility,
    optimal_union_order,
)
from probe_affine_weight_packing import decoder_temporal_values
from probe_temporal_weight_guard import quantized_weights
from report_winograd import write_table
from temporal_source_screen import encode_source


SOURCES = (
    "probe_affine_packed_execution.py",
    "affine_packed_execution.py",
    "affine_temporal_execution.py",
    "affine_temporal.py",
    "affine_weight_packing.py",
    "probe_affine_weight_packing.py",
    "probe_temporal_weight_guard.py",
    "two_tap_temporal.py",
    "zero_aware_temporal.py",
    "exact_temporal_winograd.py",
    "winograd_streaming.py",
    "temporal_source_screen.py",
    "winograd_input_encoding.py",
    "activation_pilot.py",
)


def summarize(stats):
    return {
        key: sum(value) if isinstance(value, list) else value
        for key, value in stats.items()
    }


def canonical(codes, exponents, windows, *, force_direct=False):
    results, counters = [], {}
    for receiving in windows:
        output, stats = evaluate_plain(
            codes, exponents, receiving, force_direct=force_direct, epilogue="int32"
        )
        results.append(output)
        for key, value in summarize(stats).items():
            counters[key] = counters.get(key, 0) + value
    return torch.cat(results, dim=2), counters


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument(
        "--max-layers", type=int, default=0, help="0 uses every paired layer"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.max_layers < 0:
        parser.error("nonnegative layer limit required")
    torch.set_num_threads(4)
    capture_path = args.capture / "report.json"
    capture = json.loads(capture_path.read_text())
    if (
        capture["status"] != "complete"
        or not capture["capture_matches_native"]
        or revision(ROOT)["dirty"]
    ):
        raise ValueError("complete native capture and committed clean source required")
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
        raise ValueError("pinned coefficient file changed")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": 1,
        "kind": "bank-compatible-affine-sample-execution",
        "status": "running",
        "experiments": revision(ROOT),
        "capture_sha256": digest(capture_path),
        "checkpoint": checkpoint,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "source_sha256": {name: digest(ROOT / "scripts" / name) for name in SOURCES},
        "settings": {
            "K": 256,
            "N": 128,
            "source_bits": 8,
            "weight_bits": 8,
            "k_order": "tap-major",
            "weight_source_dtype": "bfloat16",
            "affine_epilogue": "int32",
            "max_layers": args.max_layers,
            "layouts": ["canonical", "affine-first", "optimal-union"],
            "bank_mapping": "original_column modulo128; independent bank addresses",
        },
        "rows": [],
        "evidence": [],
        "layers": [],
        "limitations": [
            "Conditional output-bank interface, not a confirmed hardware implementation",
            "Native isolated paired samples, not a changed full-network trajectory or task-quality result",
            "Window A8 encoding differs from unique-source producer history; it is a separate declared input contract",
            "Maps use immutable weights only; current reductions choose paths without a receiving product oracle",
            "Source plans are reusable across N; reference Python preparations do not measure deployed observer cost",
            "Direct outputs are offline identity controls, never runtime policy input",
            "Per-K scatter occurs before ordered FP32 accumulation; routing/address/weight loading costs remain unmeasured",
            "Issued matrix vectors are not hardware cycles or energy; integer conversion and correction counters are explicit",
        ],
    }
    calls = [
        (index, call) for index, call in enumerate(capture["calls"]) if "arrays" in call
    ]
    names = sorted({call["layer"] for _, call in calls})
    if args.max_layers:
        names = names[: args.max_layers]
    with safe_open(weight_path, framework="pt", device="cpu") as archive:
        for layer in names:
            weight = archive.get_tensor(f"decoder.{layer}.weight")
            q_weight, weight_exponent = quantized_weights(
                decoder_temporal_values(weight), 8
            )
            flags = column_eligibility(q_weight.numpy())
            maps = {
                "affine-first": bank_preserving_order(flags.affine),
                "optimal-union": optimal_union_order(flags),
            }
            prepared = {
                name: prepare_packed(q_weight, weight_exponent, mapping)
                for name, mapping in maps.items()
            }
            ordinary = [
                prepare_plain(
                    q_weight[:, :, first : first + 128],
                    weight_exponent[:, first : first + 128],
                )
                for first in range(0, q_weight.shape[2], 128)
            ]
            layer_path = args.output / f"layer{len(report['layers']):03d}-weights.npz"
            np.savez_compressed(
                layer_path,
                codes=q_weight.numpy(),
                exponents=weight_exponent.numpy(),
                **maps,
            )
            report["layers"].append(
                {
                    "layer": layer,
                    "file": layer_path.name,
                    "sha256": digest(layer_path),
                    "descriptor_bytes_per_layout": prepared[
                        "optimal-union"
                    ].descriptor_bytes,
                }
            )
            for index, call in calls:
                if call["layer"] != layer:
                    continue
                source_path = args.capture / call["arrays"]
                if digest(source_path) != call["arrays_sha256"]:
                    raise ValueError("native sample changed")
                with np.load(source_path, allow_pickle=False) as arrays:
                    source = torch.from_numpy(arrays["source"].copy()).bfloat16()
                channels = call["input_shape"][1]
                source = (
                    source.reshape(*source.shape[:-1], channels, 3, 3)
                    .permute(0, 1, 2, 4, 5, 3)
                    .flatten(-3)
                )
                saved = {}
                for pair, values in enumerate(source):
                    codes, exponents = encode_source(values, 8)
                    direct, direct_stats = canonical(
                        codes, exponents, ordinary, force_direct=True
                    )
                    baseline, baseline_stats = canonical(codes, exponents, ordinary)
                    if direct.numpy().tobytes() != baseline.numpy().tobytes():
                        raise ValueError(
                            "canonical affine path changed direct output bytes"
                        )
                    prefix = f"pair{pair}-"
                    saved.update(
                        {
                            prefix + "codes": codes.numpy(),
                            prefix + "exponents": exponents.numpy(),
                            prefix + "direct": direct.numpy(),
                            prefix + "canonical": baseline.numpy(),
                        }
                    )
                    policies = [("canonical", baseline_stats)]
                    for layout, receiving in prepared.items():
                        output, stats = evaluate_packed(codes, exponents, receiving)
                        if output.numpy().tobytes() != direct.numpy().tobytes():
                            raise ValueError(
                                "per-K layout changed encoded direct output bytes"
                            )
                        saved[prefix + layout] = output.numpy()
                        policies.append((layout, stats))
                    for layout, stats in policies:
                        report["rows"].append(
                            {
                                "call": index,
                                "layer": layer,
                                "pair": pair,
                                "layout": layout,
                                "sampled_output_rows": 2 * codes.shape[1],
                                "output_columns": q_weight.shape[2],
                                "direct_partial_vectors": direct_stats[
                                    "issued_partial_vectors"
                                ],
                                "canonical_affine_partial_vectors": baseline_stats[
                                    "issued_partial_vectors"
                                ],
                                "output_bytes_equal_direct": True,
                                **stats,
                            }
                        )
                evidence = args.output / f"call{index:04d}.npz"
                np.savez_compressed(evidence, **saved)
                report["evidence"].append(
                    {
                        "call": index,
                        "layer": layer,
                        "file": evidence.name,
                        "sha256": digest(evidence),
                        "source_sha256": digest(source_path),
                    }
                )
                write_json(args.output / "report.json", report)
                print(layer, index, "all paired outputs byte exact", flush=True)
            del prepared, ordinary
    report["status"] = "complete"
    write_json(args.output / "report.json", report)
    write_table(args.output / "rows.csv", report["rows"])
    for layout in ("canonical", "affine-first", "optimal-union"):
        rows = [row for row in report["rows"] if row["layout"] == layout]
        print(
            layout,
            {
                key: sum(row.get(key, 0) for row in rows)
                for key in (
                    "issued_partial_vectors",
                    "affine_correction_vector_updates",
                    "affine_weight_correction_vector_updates",
                    "integer_core_conversion_values",
                    "scattered_partial_values",
                )
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
