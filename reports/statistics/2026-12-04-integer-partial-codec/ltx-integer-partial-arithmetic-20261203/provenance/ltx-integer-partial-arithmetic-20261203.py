"""Local INT8 K256 partial/rescale arithmetic versus ordered FP32 receiving.

This explicit proposed arithmetic is not an implemented target mode. Uses only
four cached fixed-weight receivers and their three native sampled invocations.
No changed complete-model trajectory, cycle, energy or novelty claim.
"""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
MAIN = ROOT.parents[1] / "code/tensor-inference-experiments"
sys.path.insert(0, str(MAIN / "scripts"))

import numpy as np
import torch
from safetensors import safe_open

from array_evidence_audit import array_identity, digest
from experiment_evidence import local_checkpoint, save_report, source_provenance
from ltx_decoder_capture import REPOSITORY, REVISION
from projection_probe_data import arrays, fixed_weight, source_grid


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bf16_store(values):
    value = np.asarray(values, dtype=np.float32)
    require(np.isfinite(value).all(), "finite pre-store values required")
    bits = value.view(np.uint32)
    return (
        (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
    ).view(np.float32)


def ordered_product(source, receiver):
    """One ascending-K FP32 chain; products exactly representable in tested domain."""
    accumulator = np.zeros((len(source), receiver.shape[1]), dtype=np.float32)
    for ki in range(source.shape[1]):
        np.add(
            accumulator, source[:, ki, None] * receiver[ki, None, :], out=accumulator
        )
    return accumulator


def norm_metrics(actual, expected):
    delta = actual.astype(np.float64) - expected.astype(np.float64)
    return {
        "squared_error": np.sum(delta**2, axis=1).tolist(),
        "maximum_absolute_error": float(np.max(np.abs(delta))),
        "different_values": int(np.count_nonzero(actual != expected)),
        "different_bits": int(
            np.count_nonzero(
                actual.astype(np.float32).view(np.uint32)
                != expected.astype(np.float32).view(np.uint32)
            )
        ),
    }


def main():
    torch.set_num_threads(2)
    capture_root = MAIN / "results/ltx-realistic-native-projections-20261202"
    probe_root = MAIN / "results/ltx-realistic-local-probe-20261202"
    format_root = MAIN / "results/ltx-realistic-fp8-format-pilot-20261203"
    format_audit = MAIN / "results/ltx-realistic-fp8-format-audit-20261203"
    out = MAIN / "results/ltx-integer-partial-arithmetic-20261203"
    capture = json.loads((capture_root / "report.json").read_text())
    probe = json.loads((probe_root / "report.json").read_text())
    formats = json.loads((format_root / "report.json").read_text())
    audit = json.loads((format_audit / "report.json").read_text())
    require(
        all(v["status"] == "complete" for v in (capture, probe, formats, audit)),
        "complete input chain required",
    )
    require(
        audit["evidence_report_sha256"] == digest(format_root / "report.json"),
        "format evidence changed",
    )
    require(
        probe["capture_report_sha256"] == digest(capture_root / "report.json"),
        "capture changed",
    )
    checkpoint = local_checkpoint(REPOSITORY, REVISION, None)
    mapping = json.loads(
        (
            checkpoint / "transformer/diffusion_pytorch_model.safetensors.index.json"
        ).read_text()
    )["weight_map"]
    selected_blocks = {
        min(w["block"] for w in probe["weights"]),
        max(w["block"] for w in probe["weights"]),
    }
    weights = [w for w in probe["weights"] if w["block"] in selected_blocks]
    require(len(weights) == 4, "expected two blocks with two receiving projections")
    out.mkdir(exist_ok=False)
    report = {
        "status": "running",
        "scope": __doc__,
        "producer_sha256": digest(Path(__file__)),
        **source_provenance(
            MAIN,
            (
                "array_evidence_audit.py",
                "experiment_evidence.py",
                "ltx_decoder_capture.py",
                "projection_probe_data.py",
            ),
        ),
        "capture_report_sha256": digest(capture_root / "report.json"),
        "probe_report_sha256": digest(probe_root / "report.json"),
        "format_report_sha256": digest(format_root / "report.json"),
        "format_audit_sha256": digest(format_audit / "report.json"),
        "arithmetic": {
            "source": "preserved INT8/POT RNE or one SR16 draw; exact BF16 reconstruction",
            "weights": "fixed checkpoint INT8/POT K256/N128; exact BF16 reconstruction",
            "partials": "exact signed INT32 dot of <=256 codes; POT scale in FP32; ascending-K256 FP32 sum",
            "control": "ascending scalar-K FP32 product/add chain; products exact in validated normal POT domain, hence equivalent to fma chain",
            "store": "FP32 native bias then nearest-even BF16 store",
        },
        "limitations": [
            "Proposed INT8 mode, not a certificate of any target instruction or accelerator",
            "Only four cached receivers, three invocations each, four sampled native rows",
            "No adaptive masks or complete modified-model trajectory",
            "FP64 ideal products are comparison references; original quantization risk excludes receiving roundoff",
            "No cycles, physical traffic, energy or novelty claim",
        ],
        "weights": [],
        "calls": [],
    }
    target = out / "report.json"
    save_report(target, report)
    source_calls = {(c["checkpoint_key"], c["step"]): c for c in capture["calls"]}
    try:
        for entry in weights:
            key = entry["checkpoint_key"]
            with safe_open(
                checkpoint / "transformer" / mapping[key], framework="pt", device="cpu"
            ) as reader:
                native = reader.get_tensor(key).float().numpy()
            require(
                array_identity(native) == entry["native_weight_identity"],
                "native receiver changed",
            )
            receiver, weight_exponents = fixed_weight(native.T)
            require(
                array_identity(receiver) == entry["fixed_weight_identity"],
                "fixed receiver changed",
            )
            k, n = receiver.shape
            require(k % 256 == n % 128 == 0, "full K256/N128 blocks required")
            weight_scales = np.ldexp(
                np.ones_like(weight_exponents, dtype=np.float32), weight_exponents
            )
            weight_codes = np.empty((k, n), dtype=np.int32)
            for group, ki in enumerate(range(0, k, 256)):
                expanded = np.repeat(weight_scales[group], 128)
                normalized = receiver[ki : ki + 256] / expanded
                require(
                    np.array_equal(normalized, np.rint(normalized))
                    and np.max(np.abs(normalized)) <= 127,
                    "INT8 receiver code domain",
                )
                weight_codes[ki : ki + 256] = normalized.astype(np.int32)
            receiver32 = receiver.astype(np.float32)
            require(
                bf16_store(receiver32).tobytes() == receiver32.tobytes(),
                "receiver not exactly BF16",
            )
            bias_key = key.removesuffix(".weight") + ".bias"
            if bias_key in mapping:
                with safe_open(
                    checkpoint / "transformer" / mapping[bias_key],
                    framework="pt",
                    device="cpu",
                ) as reader:
                    bias = reader.get_tensor(bias_key).float().numpy()
            else:
                bias = np.zeros(n, dtype=np.float32)
            filename = f"weight{len(report['weights']):02d}.npz"
            np.savez_compressed(
                out / filename, weight_exponents=weight_exponents, bias=bias
            )
            report["weights"].append(
                {
                    "key": key,
                    "shape_kn": [k, n],
                    "native_identity": entry["native_weight_identity"],
                    "fixed_identity": entry["fixed_weight_identity"],
                    "codes_identity": array_identity(weight_codes),
                    "arrays": filename,
                    "arrays_sha256": digest(out / filename),
                }
            )
            for format_call in [
                c for c in formats["calls"] if c["checkpoint_key"] == key
            ]:
                inputs = arrays(capture_root, source_calls[key, format_call["step"]])
                stored = arrays(format_root, format_call)
                scales, _, expanded = source_grid(inputs["source_rows"])
                scales = scales.astype(np.float32)
                source_exponents = np.frexp(scales)[1] - 1
                combined = source_exponents[:, :, None] + weight_exponents[None, :, :]
                require(
                    np.min(combined) >= -126 and np.max(combined) <= 113,
                    "products outside exact normal FP32 POT domain",
                )
                payload = dict(source_scales=scales)
                comparisons = {}
                for rounding in ("rne", "sr16"):
                    source = stored[f"source_int8_{rounding}"]
                    normalized = source / expanded
                    require(
                        np.array_equal(normalized, np.rint(normalized))
                        and np.max(np.abs(normalized)) <= 127,
                        "INT8 source code domain",
                    )
                    source_codes = normalized.astype(np.int32)
                    source32 = source.astype(np.float32)
                    require(
                        bf16_store(source32).tobytes() == source32.tobytes(),
                        "source not exactly BF16",
                    )
                    integer_partials = []
                    partials = []
                    accumulated = np.zeros((len(source), n), dtype=np.float32)
                    integer_reference = np.zeros((len(source), n), dtype=np.float64)
                    for group, ki in enumerate(range(0, k, 256)):
                        codes = (
                            source_codes[:, ki : ki + 256] @ weight_codes[ki : ki + 256]
                        )
                        require(
                            np.max(np.abs(codes)) <= 256 * 127**2 < 2**22,
                            "partial accumulator bound",
                        )
                        step = (
                            scales[:, group, None]
                            * np.repeat(weight_scales[group], 128)[None, :]
                        )
                        decoded = codes.astype(np.float32) * step
                        exact = codes.astype(np.float64) * step.astype(np.float64)
                        require(
                            np.array_equal(decoded.astype(np.float64), exact),
                            "scaled partial not exactly FP32",
                        )
                        accumulated += decoded
                        integer_reference += exact
                        integer_partials.append(codes)
                        partials.append(decoded)
                    ideal = stored[f"w8-a8-{rounding}"]
                    require(
                        np.allclose(integer_reference, ideal, rtol=2e-12, atol=1e-14),
                        "integer real-valued sum differs from preserved product",
                    )
                    ordered = ordered_product(source32, receiver32)
                    partial_store = bf16_store(accumulated + bias)
                    ordered_store = bf16_store(ordered + bias)
                    ideal_store = bf16_store(
                        (ideal + bias.astype(np.float64)).astype(np.float32)
                    )
                    comparisons[rounding] = {
                        "fp32_partial_vs_ordered": norm_metrics(accumulated, ordered),
                        "fp32_partial_vs_ideal": norm_metrics(accumulated, ideal),
                        "fp32_ordered_vs_ideal": norm_metrics(ordered, ideal),
                        "bf16_partial_vs_ordered": norm_metrics(
                            partial_store, ordered_store
                        ),
                        "bf16_partial_vs_ideal_store": norm_metrics(
                            partial_store, ideal_store
                        ),
                        "bf16_ordered_vs_ideal_store": norm_metrics(
                            ordered_store, ideal_store
                        ),
                        "gated_arithmetic_error_squared": np.sum(
                            (
                                (
                                    accumulated.astype(np.float64)
                                    - ordered.astype(np.float64)
                                )
                                * inputs["gate_rows"]
                            )
                            ** 2,
                            axis=1,
                        ).tolist(),
                        "residual_squared": np.sum(
                            inputs["skip_rows"].astype(np.float64) ** 2, axis=1
                        ).tolist(),
                        "source_combined_exponent_minmax": [
                            int(combined.min()),
                            int(combined.max()),
                        ],
                    }
                    payload.update(
                        {
                            f"{rounding}_source_codes": source_codes.astype(np.int8),
                            f"{rounding}_integer_partials": np.stack(
                                integer_partials, axis=1
                            ),
                            f"{rounding}_scaled_partials": np.stack(partials, axis=1),
                            f"{rounding}_partial_fp32": accumulated,
                            f"{rounding}_ordered_fp32": ordered,
                            f"{rounding}_ideal_fp64": ideal,
                            f"{rounding}_partial_bf16": partial_store,
                            f"{rounding}_ordered_bf16": ordered_store,
                            f"{rounding}_ideal_bf16": ideal_store,
                        }
                    )
                filename = f"call{len(report['calls']):03d}.npz"
                np.savez_compressed(out / filename, **payload)
                report["calls"].append(
                    {
                        "checkpoint_key": key,
                        "block": format_call["block"],
                        "operation": format_call["operation"],
                        "step": format_call["step"],
                        "rows": len(inputs["source_rows"]),
                        "capture_arrays": source_calls[key, format_call["step"]][
                            "arrays"
                        ],
                        "format_arrays": format_call["arrays"],
                        "arrays": filename,
                        "arrays_sha256": digest(out / filename),
                        "comparisons": comparisons,
                    }
                )
                save_report(target, report)
                print(
                    "CALL", len(report["calls"]), key, format_call["step"], flush=True
                )
        report["status"] = "complete"
        save_report(target, report)
    except Exception as error:
        report.update(
            status="failed",
            failure={"type": type(error).__name__, "message": str(error)},
        )
        save_report(target, report)
        raise


if __name__ == "__main__":
    main()
