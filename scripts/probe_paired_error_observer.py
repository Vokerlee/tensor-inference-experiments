#!/usr/bin/env python3
"""Replay paired-error observers on frozen native bilinear-filter regions.

No candidate receiving product or modified neural graph is executed. Saved
candidate errors are evaluation labels, never inputs to weight preparation
or the observer. Both algorithm observers are charged in a future selector.
"""

import argparse
import hashlib
import json
from math import ceil
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

from activation_pilot import ROOT, digest, revision, write_json
from bilinear_observer_inputs import prepare_inputs
from paired_error_model import prepare, predict
from paired_error_metadata import encode_geometry, decode_geometry
from campaign_source_audit import verify_source


SOURCES = (
    "probe_paired_error_observer.py",
    "bilinear_observer_inputs.py",
    "paired_error_model.py",
    "paired_error_metadata.py",
    "coefficient_codecs.py",
    "block_scale_formats.py",
    "symbolic_fourier_46.py",
    "symbolic_fourier.py",
    "bilinear_filter_forms.py",
    "rational_winograd.py",
    "winograd_reference.py",
    "winograd_streaming.py",
    "zero_product_rows.py",
    "activation_pilot.py",
    "activation_policies.py",
    "campaign_source_audit.py",
)
FORMATS = ("fp64", "fp32", "pot", "dyadic3")
FAMILIES = ("f2", "sfc46")
MARGINS = (0.75, 0.9, 1, 1.25, 2)


def as_array(value):
    return value.detach().cpu().numpy()


def save_arrays(path, **arrays):
    np.savez_compressed(path, **arrays)
    return {"arrays": path.name, "arrays_sha256": digest(path)}


def summarize_policies(operators, estimates, labels, output):
    baseline = np.concatenate([labels[i][0] for i in range(len(operators))])
    candidate = np.concatenate([labels[i][1] for i in range(len(operators))])
    bv = np.concatenate(
        [
            np.full(len(labels[i][0]), op["baseline_vectors_per_region"])
            for i, op in enumerate(operators)
        ]
    )
    cv = np.concatenate(
        [
            np.full(len(labels[i][0]), op["candidate_vectors_per_region"])
            for i, op in enumerate(operators)
        ]
    )
    wide = np.concatenate(
        [
            np.full(len(labels[i][0]), not op["narrow_control"])
            for i, op in enumerate(operators)
        ]
    )
    arrays = {
        "baseline_error_squared": baseline,
        "candidate_error_squared": candidate,
        "baseline_vectors": bv,
        "candidate_vectors": cv,
        "wide": wide,
    }
    policies = []
    for rank in (0, 1, 2):
        for format in FORMATS:
            pb = np.concatenate(
                [estimates[(i, "f2", rank, format)] for i in range(len(operators))]
            )
            pc = np.concatenate(
                [estimates[(i, "sfc46", rank, format)] for i in range(len(operators))]
            )
            for index, margin in enumerate(MARGINS):
                take = (
                    wide
                    & (cv < bv)
                    & np.isfinite(pb)
                    & np.isfinite(pc)
                    & (pb >= 0)
                    & (pc >= 0)
                    & (pc <= margin * pb)
                )
                key = f"r{rank}-{format}-margin{index}"
                arrays[key] = take
                policies.append(
                    {
                        "rank": rank,
                        "format": format,
                        "estimated_ratio_limit": margin,
                        "mask": key,
                        "accepted_regions": int(take.sum()),
                        "actual_sse_increase_regions": int(
                            (take & (candidate > baseline)).sum()
                        ),
                        "nominal_dense_saved_vectors": int(np.sum((bv - cv)[take])),
                        "nominal_dense_baseline_vectors": int(bv.sum()),
                        "baseline_sample_sse": float(baseline.sum()),
                        "selected_sample_sse": float(
                            np.where(take, candidate, baseline).sum()
                        ),
                    }
                )
    return policies, save_arrays(output / "policies.npz", **arrays)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-probe", type=Path, required=True)
    parser.add_argument("--candidate-probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if revision(ROOT)["dirty"]:
        raise ValueError("committed clean observer source required")
    source_path = args.source_probe / "report.json"
    candidate_path = args.candidate_probe / "report.json"
    source = json.loads(source_path.read_text())
    candidate = json.loads(candidate_path.read_text())
    if (
        source["status"] != "complete"
        or not source["native_matches_capture"]
        or candidate["status"] != "complete"
        or not candidate["standard_outputs_byte_exact"]
        or candidate["source_probe_sha256"] != digest(source_path)
        or candidate["kind"] != "verified-flat-bilinear-family-probe"
        or candidate["checkpoint"] != source["checkpoint"]
        or candidate["engine"] != source["engine"]
        or candidate["product_library_sha256"] != source["product_library_sha256"]
        or len(candidate["operators"]) != len(source["operators"])
    ):
        raise ValueError("matched complete native and Hermitian label probes required")
    verify_source(source, ROOT)
    verify_source(candidate, ROOT)
    torch.set_num_threads(4)
    checkpoint = source["checkpoint"]
    filename = "vae/diffusion_pytorch_model.safetensors"
    weight_path = (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + checkpoint["repository"].replace("/", "--"))
        / "snapshots"
        / checkpoint["revision"]
        / filename
    )
    if digest(weight_path) != checkpoint["files_sha256"][filename]:
        raise ValueError("pinned cached checkpoint changed")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": 1,
        "kind": "paired-error-observer-probe",
        "status": "running",
        "experiments": revision(ROOT),
        "checkpoint": checkpoint,
        "label_engine": candidate["engine"],
        "label_product_library_sha256": candidate["product_library_sha256"],
        "source_probe_sha256": digest(source_path),
        "candidate_probe_sha256": digest(candidate_path),
        "source_probe": args.source_probe.name,
        "candidate_probe": args.candidate_probe.name,
        "torch": torch.__version__,
        "source_sha256": {name: digest(ROOT / "scripts" / name) for name in SOURCES},
        "settings": {
            "ranks": [0, 1, 2],
            "coefficient_formats": list(FORMATS),
            "estimated_ratio_limits": list(MARGINS),
            "K": 256,
            "N": 128,
            "activation_format": "linear",
            "weight_format": "linear",
            "activation_bits": 8,
            "weight_bits": 8,
            "execution": "CPU observations only",
        },
        "operators": [],
        "rows": [],
        "limitations": [
            "Standard weight-only low-rank/block-diagonal surrogate; no new-theorem or strict local-error guarantee",
            "Current source encoding is repeated for both algorithms; observations do not make those transforms/encodings or their buffers free",
            "Packed coefficients are actual containers, but this oracle decodes them into floating temporaries; no native packed observer reader or traffic/energy claim",
            "Source encoding, residual formation, all reductions, metadata delivery, matrix mode changes and finite buffers need target hardware pricing",
            "Saved actual errors evaluate decisions only; reused native regions are not a modified full graph, a pristine holdout or generative task-quality evidence",
            "Prepared factors are weight-only; this probe does not independently reproduce GPU candidate codes or all rounding effects in the native error",
        ],
    }
    report_path = args.output / "report.json"
    write_json(report_path, report)
    estimates = {}
    labels = {}
    with safe_open(weight_path, framework="pt", device="cpu") as archive:
        for number, operator in enumerate(source["operators"]):
            label_operator = candidate["operators"][number]
            if label_operator["layer"] != operator["layer"]:
                raise ValueError("native operator order changed")
            paths = [
                (args.source_probe / operator["arrays"], operator["arrays_sha256"]),
                (
                    args.candidate_probe / label_operator["arrays"],
                    label_operator["arrays_sha256"],
                ),
            ]
            if any(
                path.name != record["arrays"] or digest(path) != sha
                for (path, sha), record in zip(paths, (operator, label_operator))
            ):
                raise ValueError("frozen operator containers changed")
            weight = (
                archive.get_tensor("decoder." + operator["layer"] + ".weight")
                .bfloat16()
                .float()
            )
            if (
                hashlib.sha256(as_array(weight).tobytes()).hexdigest()
                != operator["weight_fp32_sha256"]
            ):
                raise ValueError("BF16-derived operator coefficients changed")
            directory = args.output / f"operator{number:03d}"
            directory.mkdir()
            record = {
                "operator": number,
                "layer": operator["layer"],
                "narrow_control": operator["shape_only_bf16_f4_preferred_to_int8_f2"],
                "source_arrays_sha256": operator["arrays_sha256"],
                "candidate_arrays_sha256": label_operator["arrays_sha256"],
                "families": [],
            }
            with np.load(paths[0][0], allow_pickle=False) as captured, np.load(
                paths[1][0], allow_pickle=False
            ) as observed:
                patches = torch.from_numpy(captured["patches"])
                baseline = captured[
                    ("f4-bf16" if record["narrow_control"] else "f2-linear")
                    + "-error_squared"
                ]
                labels[number] = (baseline, observed["sfc4-46-linear-error_squared"])
                windows = ceil(weight.shape[0] / 128)
                record.update(
                    baseline_vectors_per_region=(
                        operator["f4_bf16_work"]["bf16_partial_vectors"] // len(patches)
                        if record["narrow_control"]
                        else 64 * ceil(weight.shape[1] / 256) * windows
                    ),
                    candidate_vectors_per_region=46
                    * ceil(weight.shape[1] / 256)
                    * windows,
                )
                for family in FAMILIES:
                    state = prepare_inputs(patches, weight, family)
                    input_path = directory / (family + "-input.npz")
                    label = (
                        captured["f2-linear-error_squared"]
                        if family == "f2"
                        else observed["sfc4-46-linear-error_squared"]
                    )
                    input_record = save_arrays(
                        input_path,
                        source_fp32=as_array(state.source),
                        codes=as_array(state.codes),
                        scales=as_array(state.scales),
                        inverse_energy=as_array(state.inverse_energy),
                        actual_error_squared=label,
                        baseline_error_squared=baseline,
                    )
                    record["families"].append(
                        {
                            "family": family,
                            "regions": state.regions,
                            "subtiles": state.subtiles,
                            **input_record,
                        }
                    )
                    residuals = {
                        dtype: state.residual(dtype)
                        for dtype in (torch.float32, torch.float64)
                    }
                    difference = (
                        state.quantized_weights - state.original_weights.double()
                    )
                    for rank in (0, 1, 2):
                        original_geometry = prepare(
                            state.quantized_weights,
                            difference,
                            rank,
                            dtype=torch.float64,
                        )
                        for format in FORMATS:
                            packed = None
                            if format in ("pot", "dyadic3"):
                                packed = encode_geometry(original_geometry, format)
                                geometry = decode_geometry(packed)
                            else:
                                geometry = original_geometry.to(
                                    dtype=(
                                        torch.float64
                                        if format == "fp64"
                                        else torch.float32
                                    )
                                )
                            x, delta = residuals[geometry.delta_factor.dtype]
                            prediction = predict(x, delta, geometry)
                            common = state.region_estimates(prediction.energy)
                            arrays = {
                                "factor_delta": as_array(geometry.delta_factor),
                                "factor_source": as_array(geometry.source_factor),
                                "residual_factor": as_array(geometry.residual_factor),
                                "projection_states": as_array(prediction.projected),
                                "residual_energy": as_array(prediction.residual_energy),
                                "plane_energy": as_array(prediction.energy),
                                "region_estimate": as_array(common),
                            }
                            if format == "fp64":
                                arrays["output_basis"] = as_array(
                                    original_geometry.basis
                                )
                            if packed is not None:
                                arrays.update(
                                    packed_codes=as_array(packed.codes),
                                    packed_exponents=as_array(packed.exponents),
                                )
                            model_path = directory / f"{family}-rank{rank}-{format}.npz"
                            row = {
                                "operator": number,
                                "layer": operator["layer"],
                                "family": family,
                                "rank": rank,
                                "format": format,
                                "arithmetic_dtype": str(geometry.delta_factor.dtype),
                                "input_arrays": input_path.name,
                                "runtime_factor_bytes": geometry.runtime_metadata_bytes,
                                "stored_factor_bytes": (
                                    packed.metadata_bytes
                                    if packed is not None
                                    else geometry.runtime_metadata_bytes
                                ),
                                "decoded_factor_temporary_bytes": (
                                    geometry.runtime_metadata_bytes
                                    if packed is not None
                                    else 0
                                ),
                                "source_residual_formation_scalars": state.codes.numel(),
                                "spatial_weighting_multiplications": prediction.energy.numel(),
                                "nonfinite_region_estimates": int(
                                    (~torch.isfinite(common)).sum()
                                ),
                                "work": prediction.work,
                                **save_arrays(model_path, **arrays),
                            }
                            report["rows"].append(row)
                            estimates[(number, family, rank, format)] = as_array(common)
            report["operators"].append(record)
            write_json(report_path, report)
            print(
                number, operator["layer"], "all observer controls preserved", flush=True
            )
    report["policies"], report["policy_arrays"] = summarize_policies(
        report["operators"], estimates, labels, args.output
    )
    report["status"] = "complete"
    write_json(report_path, report)


if __name__ == "__main__":
    main()
