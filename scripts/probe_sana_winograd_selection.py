#!/usr/bin/env python3
"""Probe F2/F4 error observations on shared native SANA output regions.

Every candidate receives the same frozen 6x6 BF16 input patch. All products
are diagnostic comparisons; no candidate output or full receiving product
is input to the proposed bounded observer. This is not a changed model run.
"""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download
import numpy as np
import torch
import torch.nn.functional as functional

from activation_pilot import ENGINE, ROOT, digest, revision, write_json
from linear_error_sketch import observe
from modern_models import SANA
from report_winograd import write_table
from winograd_decoder_pilot import eligible
from winograd_error_observer import evaluate, evaluate_bf16, flatten_patches, prepare
from winograd_rounding_pilot import selected_tiles
from winograd_streaming import use_product_backend


SOURCES = (
    "probe_sana_winograd_selection.py",
    "modern_models.py",
    "winograd_error_observer.py",
    "linear_error_sketch.py",
    "block_scale_formats.py",
    "winograd_reference.py",
    "winograd_streaming.py",
    "winograd_rounding_pilot.py",
    "winograd_decoder_pilot.py",
    "activation_pilot.py",
)
RANKS = (2, 4, 8, 16)
DTYPES = {"fp64": torch.float64, "fp32": torch.float32, "bf16": torch.bfloat16}


def as_array(value):
    return value.detach().cpu().numpy()


def squared_norm(values):
    return values.double().flatten(1).square().sum(1)


@torch.inference_mode()
def main():
    from diffusers import AutoencoderDC

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--input-index", type=int, default=0)
    parser.add_argument("--tiles", type=int, default=16)
    parser.add_argument("--seed", type=int, default=60705)
    parser.add_argument("--engine-library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.input_index < 0 or args.tiles < 1:
        parser.error("nonnegative input index and positive sample count required")
    if revision(ROOT)["dirty"] or revision(ENGINE)["dirty"]:
        raise ValueError("committed clean sources required")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    input_path = args.inputs / "inputs.npz"
    manifest_path = args.inputs / "inputs.json"
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest["status"] != "complete"
        or digest(input_path) != manifest["arrays_sha256"]
    ):
        raise ValueError("complete unchanged native decoder input required")
    with np.load(input_path, allow_pickle=False) as data:
        inputs = data["inputs"][args.input_index : args.input_index + 1].copy()
        reference_output = data["raw"][args.input_index : args.input_index + 1].copy()
    if len(inputs) != 1:
        raise ValueError("selected native input is unavailable")
    directory = Path(
        snapshot_download(
            SANA[0], revision=SANA[1], allow_patterns=["vae/*"], local_files_only=True
        )
    )
    checkpoint = {
        "repository": SANA[0],
        "revision": SANA[1],
        "files_sha256": {
            str(path.relative_to(directory)): digest(path)
            for path in sorted((directory / "vae").glob("*"))
            if path.is_file()
        },
    }
    for name, sha in checkpoint["files_sha256"].items():
        if manifest["checkpoint"]["files_sha256"].get(name) != sha:
            raise ValueError("captured decoder checkpoint changed")
    model = AutoencoderDC.from_pretrained(
        directory, subfolder="vae", torch_dtype=torch.bfloat16
    )
    model.eval().requires_grad_(False).to("cuda")
    layers = {
        name: layer
        for name, layer in eligible(model.decoder).items()
        if layer.out_channels >= 128
    }
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": 1,
        "kind": "sana-common-output-winograd-selection-probe",
        "status": "running",
        "experiments": revision(ROOT),
        "engine": revision(ENGINE),
        "checkpoint": checkpoint,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "product_backend": "engine",
        "product_library_sha256": digest(args.engine_library),
        "input_sha256": digest(input_path),
        "input_manifest_sha256": digest(manifest_path),
        "inputs": manifest,
        "source_sha256": {name: digest(ROOT / "scripts" / name) for name in SOURCES},
        "settings": {
            "input_index": args.input_index,
            "tiles": args.tiles,
            "seed": args.seed,
            "ranks": list(RANKS),
            "coefficient_dtypes": list(DTYPES),
            "K": 256,
            "N": 128,
            "source_scope": "unchanged native layer inputs; complete 4x4 output regions",
            "projection": "independent Gaussian output directions, maximum rank16, no normalization",
        },
        "operators": [],
        "rows": [],
        "limitations": [
            "Reused native SANA inputs and isolated regions; no modified full-model trajectory or generative task-quality result",
            "Four candidate products and FP64 direct convolution are offline controls, never deployed decision inputs",
            "Static projected receiver and coefficient-error arrays use fixed weights only; no activation calibration",
            "Current residual and raw input feed bounded linear observations; arithmetic counts exclude transforms, norm, dispatch and buffering",
            "Small-rank observations can miss error directions; no pointwise or adaptive-query confidence guarantee is claimed",
            "Practical FP32 residuals omit exact input-transform rounding residuals; measured discrepancy remains explicit",
            "BF16 metadata is numerically reconstructed with FP32 reduction; no native observer throughput claim",
            "INT8 K256/N128 is a proposed mode; native BF16 integer-valued products are numerical oracles",
            "Matrix vectors, observer arithmetic and retained bytes are not target-chip cycles or energy",
        ],
    }
    report_path = args.output / "report.json"
    write_json(report_path, report)

    def hook(name):
        def measure(layer, arguments, native_output):
            number = len(report["operators"])
            if native_output.shape[-2] % 4 or native_output.shape[-1] % 4:
                raise ValueError(
                    "this common-region screen requires complete output tiles"
                )
            patches, indices = selected_tiles(
                arguments[0], 4, layer.padding[0], args.tiles
            )
            raw = flatten_patches(patches).float()
            reference = functional.conv2d(
                patches.double(),
                layer.weight.double(),
                None if layer.bias is None else layer.bias.double(),
            )
            generator = torch.Generator().manual_seed(args.seed + number)
            projection = torch.randn(
                layer.out_channels,
                4,
                4,
                max(RANKS),
                generator=generator,
                dtype=torch.float64,
            ).cuda()
            arrays = {
                "patches": as_array(patches.float()),
                "selected_indices": as_array(indices),
                "reference_fp64": as_array(reference),
                "projection": as_array(projection),
            }
            row = {
                "layer": name,
                "input_shape": list(arguments[0].shape),
                "output_shape": list(native_output.shape),
                "patch_shape": list(patches.shape),
                "weight_fp32_sha256": hashlib.sha256(
                    as_array(layer.weight.float()).tobytes()
                ).hexdigest(),
                "bias_fp32_sha256": (
                    None
                    if layer.bias is None
                    else hashlib.sha256(
                        as_array(layer.bias.float()).tobytes()
                    ).hexdigest()
                ),
            }
            norm = squared_norm(reference)
            for control_tile in (2, 4):
                control, control_work = evaluate_bf16(
                    patches, layer.weight.float(), tile=control_tile
                )
                if layer.bias is not None:
                    control += layer.bias.float()[None, :, None, None]
                arrays[f"f{control_tile}-bf16-output"] = as_array(control)
                arrays[f"f{control_tile}-bf16-error_squared"] = as_array(
                    squared_norm(control.double() - reference)
                )
                row[f"f{control_tile}_bf16_work"] = control_work
            row["shape_only_bf16_f4_preferred_to_int8_f2"] = 9 * (
                (layer.in_channels + 127) // 128
            ) <= 16 * ((layer.in_channels + 255) // 256)
            for tile in (2, 4):
                for format in ("pot", "linear"):
                    label = f"f{tile}-{format}"
                    prepared = prepare(
                        layer.weight.float(), projection, tile=tile, format=format
                    )
                    candidate, residual, work = evaluate(patches, prepared)
                    if layer.bias is not None:
                        candidate += layer.bias.float()[None, :, None, None]
                    difference = candidate.double() - reference
                    true_error = squared_norm(difference)
                    projected_true = torch.einsum(
                        "mnhw,nhwr->mr", difference, projection
                    )
                    arrays[label + "-output"] = as_array(candidate)
                    arrays[label + "-error_squared"] = as_array(true_error)
                    arrays[label + "-projected_error"] = as_array(projected_true)
                    for dtype_name, dtype in DTYPES.items():
                        observer = prepared.observer(dtype)
                        estimated, observer_work = observe(residual, raw, observer)
                        arrays[label + "-" + dtype_name + "-observation"] = as_array(
                            estimated
                        )
                        for rank in RANKS:
                            estimate = (
                                estimated[:, :rank].double().square().sum(1) / rank
                            )
                            observed_error = (
                                (
                                    estimated[:, :rank].double()
                                    - projected_true[:, :rank]
                                )
                                .square()
                                .sum(1)
                            )
                            for patch in range(len(patches)):
                                report["rows"].append(
                                    {
                                        "operator": number,
                                        "layer": name,
                                        "patch": patch,
                                        "candidate": label,
                                        "rank": rank,
                                        "coefficient_dtype": dtype_name,
                                        "output_error_squared": float(
                                            true_error[patch]
                                        ),
                                        "reference_squared_norm": float(norm[patch]),
                                        "estimated_error_squared": float(
                                            estimate[patch]
                                        ),
                                        "observation_arithmetic_error_squared": float(
                                            observed_error[patch]
                                        ),
                                        "integer_partial_vectors_per_region": work[
                                            "integer_partial_vectors"
                                        ]
                                        // len(patches),
                                        "observer_multiplications_per_region": observer_work[
                                            "runtime_scalar_multiplications"
                                        ]
                                        // len(patches)
                                        * rank
                                        // max(RANKS),
                                        "observer_additions_per_region": observer_work[
                                            "runtime_scalar_additions"
                                        ]
                                        // len(patches)
                                        * rank
                                        // max(RANKS),
                                        "observer_coefficient_bytes": observer_work[
                                            "coefficient_bytes"
                                        ]
                                        * rank
                                        // max(RANKS),
                                        "candidate_weight_code_bytes": work[
                                            "weight_code_bytes"
                                        ],
                                        "candidate_weight_scale_bytes": work[
                                            "weight_scale_bytes"
                                        ],
                                    }
                                )
                    del prepared
            path = args.output / f"operator{number:03d}.npz"
            np.savez_compressed(path, **arrays)
            row.update(arrays=path.name, arrays_sha256=digest(path))
            report["operators"].append(row)
            write_json(report_path, report)
            print(number, name, "common outputs and observations complete", flush=True)

        return measure

    handles = [
        layer.register_forward_hook(hook(name)) for name, layer in layers.items()
    ]
    try:
        with use_product_backend("engine", args.engine_library):
            output = model.decode(
                torch.from_numpy(inputs).to("cuda", torch.bfloat16), return_dict=False
            )[0]
        if as_array(output.float()).tobytes() != reference_output.tobytes():
            raise ValueError(
                "unchanged decoder replay differs from frozen native output"
            )
    finally:
        for handle in handles:
            handle.remove()
    if len(report["operators"]) != len(layers):
        raise ValueError("native convolution coverage changed")
    report["native_matches_capture"] = True
    report["status"] = "complete"
    write_json(report_path, report)
    write_table(args.output / "rows.csv", report["rows"])


if __name__ == "__main__":
    main()
