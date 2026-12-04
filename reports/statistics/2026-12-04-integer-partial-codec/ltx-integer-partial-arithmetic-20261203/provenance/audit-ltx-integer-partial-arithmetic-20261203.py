"""Independent local integer-partial audit with split INT64 dots and scan sums.

Rehydrates fixed weights independently; does not import the numerical producer.
NumPy scans reconstruct each ordered sum in bounded N panels. Torch is used for
checkpoint BF16 widening and an independent BF16-store primitive only.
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
from experiment_evidence import local_checkpoint, save_report
from fp8_reference_audit import integer_weight
from ltx_decoder_capture import REPOSITORY, REVISION


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(directory, record):
    path = directory / record["arrays"]
    require(digest(path) == record["arrays_sha256"], "changed array container")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def exact(actual, expected, message):
    require(
        actual.shape == expected.shape
        and actual.dtype == expected.dtype
        and actual.tobytes() == expected.tobytes(),
        message,
    )


def metrics(actual, expected):
    difference = actual.astype(np.float64) - expected.astype(np.float64)
    return {
        "squared_error": np.sum(difference**2, axis=1).tolist(),
        "maximum_absolute_error": float(np.max(np.abs(difference))),
        "different_values": int(np.count_nonzero(actual != expected)),
        "different_bits": int(
            np.count_nonzero(
                actual.astype(np.float32).view(np.uint32)
                != expected.astype(np.float32).view(np.uint32)
            )
        ),
    }


def store(value):
    return torch.from_numpy(value.copy()).bfloat16().float().numpy()


def main():
    torch.set_num_threads(2)
    evidence = MAIN / "results/ltx-integer-partial-arithmetic-20261203"
    out = MAIN / "results/ltx-integer-partial-arithmetic-audit-v2-20261203"
    report = json.loads((evidence / "report.json").read_text())
    require(report["status"] == "complete", "incomplete producer")
    capture_root = MAIN / "results/ltx-realistic-native-projections-20261202"
    format_root = MAIN / "results/ltx-realistic-fp8-format-pilot-20261203"
    for key, directory in (
        ("capture_report_sha256", capture_root),
        ("format_report_sha256", format_root),
    ):
        require(
            report[key] == digest(directory / "report.json"), "parent report changed"
        )
    capture = json.loads((capture_root / "report.json").read_text())
    formats = json.loads((format_root / "report.json").read_text())
    capture_calls = {(c["checkpoint_key"], c["step"]): c for c in capture["calls"]}
    format_calls = {(c["checkpoint_key"], c["step"]): c for c in formats["calls"]}
    checkpoint = local_checkpoint(REPOSITORY, REVISION, None)
    mapping = json.loads(
        (
            checkpoint / "transformer/diffusion_pytorch_model.safetensors.index.json"
        ).read_text()
    )["weight_map"]
    out.mkdir(exist_ok=False)
    checked = {
        "status": "running",
        "scope": __doc__,
        "auditor_sha256": digest(Path(__file__)),
        "evidence_report_sha256": digest(evidence / "report.json"),
        "weights_checked": 0,
        "calls_checked": 0,
        "code_partial_values_checked": 0,
        "ordered_output_values_checked": 0,
        "cases": [],
        "limitations": [
            "Bounded local native rows, no complete changed generation",
            "Ordinary FP32 arithmetic contract, not actual CUDA/target instruction certification",
            "L1 exactness certificate is an offline analysis, not a deployed extra matrix product",
        ],
    }
    save_report(out / "report.json", checked)
    try:
        for entry in report["weights"]:
            key = entry["key"]
            with safe_open(
                checkpoint / "transformer" / mapping[key], framework="pt", device="cpu"
            ) as reader:
                native = reader.get_tensor(key).float().numpy()
            require(
                array_identity(native) == entry["native_identity"],
                "checkpoint weight changed",
            )
            receiving = integer_weight(native).T
            require(
                array_identity(receiving) == entry["fixed_identity"],
                "independent INT8 weight mismatch",
            )
            weight_data = load(evidence, entry)
            n = receiving.shape[1]
            exponents = weight_data["weight_exponents"]
            qw = np.empty(receiving.shape, dtype=np.int64)
            for group, ki in enumerate(range(0, receiving.shape[0], 256)):
                for panel, ni in enumerate(range(0, n, 128)):
                    native_part = native[ni : ni + 128, ki : ki + 256].astype(
                        np.float64
                    )
                    maximum = np.max(np.abs(native_part))
                    step = 2.0 ** np.ceil(np.log2(maximum / 127)) if maximum else 1.0
                    require(
                        step == 2.0 ** int(exponents[group, panel]),
                        "weight scale changed",
                    )
                    qw[ki : ki + 256, ni : ni + 128] = np.rint(
                        native_part.T / step
                    ).astype(np.int64)
            require(
                array_identity(qw.astype(np.int32)) == entry["codes_identity"],
                "receiver codes differ",
            )
            checked["weights_checked"] += 1
            for call in [c for c in report["calls"] if c["checkpoint_key"] == key]:
                values = load(evidence, call)
                original = load(capture_root, capture_calls[key, call["step"]])
                reference = load(format_root, format_calls[key, call["step"]])
                scales = values["source_scales"]
                e_source = np.frexp(scales)[1] - 1
                lower_exp = (e_source[:, :, None] + exponents[None, :, :]).min(axis=1)
                row_result = {
                    "checkpoint_key": key,
                    "step": call["step"],
                    "rounding": {},
                }
                certificate_arrays = {}
                for rounding in ("rne", "sr16"):
                    qa = values[f"{rounding}_source_codes"].astype(np.int64)
                    restored = qa.astype(np.float64) * np.repeat(
                        scales.astype(np.float64), 256, axis=1
                    )
                    original_source = reference[f"source_int8_{rounding}"]
                    # Signed integer storage has one zero code. Preserve and
                    # count floating signed-zero differences explicitly; require
                    # every nonzero value to retain its exact representation.
                    require(
                        restored.shape == original_source.shape
                        and restored.dtype == original_source.dtype,
                        "source shape/type differs",
                    )
                    require(
                        np.array_equal(restored, original_source),
                        "decoded integer source values differ",
                    )
                    signed_zero_changes = int(
                        np.count_nonzero(
                            (
                                restored.view(np.uint64)
                                != original_source.view(np.uint64)
                            )
                            & (restored == 0)
                            & (original_source == 0)
                        )
                    )
                    require(
                        np.array_equal(
                            restored[restored != 0].view(np.uint64),
                            original_source[original_source != 0].view(np.uint64),
                        ),
                        "nonzero source bits differ",
                    )
                    integer_parts = []
                    float_parts = []
                    absolute_units = np.zeros((len(qa), n), dtype=np.int64)
                    cheap_units = np.zeros(
                        (len(qa), exponents.shape[1]), dtype=np.int64
                    )
                    for group, ki in enumerate(range(0, qa.shape[1], 256)):
                        # Two disjoint signed 128-code products, in INT64 throughout.
                        part = (
                            qa[:, ki : ki + 128] @ qw[ki : ki + 128]
                            + qa[:, ki + 128 : ki + 256] @ qw[ki + 128 : ki + 256]
                        )
                        integer_parts.append(part.astype(np.int32))
                        exponent = e_source[:, group, None] + exponents[None, group, :]
                        expanded_step = np.repeat(
                            np.ldexp(
                                np.ones_like(exponent, dtype=np.float64), exponent
                            ),
                            128,
                            axis=1,
                        )
                        float_parts.append((part * expanded_step).astype(np.float32))
                        # Offline exact L1 certificate, plus a cheaper panelwise metadata bound.
                        align = np.repeat(
                            np.left_shift(
                                np.ones_like(exponent, dtype=np.int64),
                                exponent - lower_exp,
                            ),
                            128,
                            axis=1,
                        )
                        absolute_units += (
                            np.abs(qa[:, ki : ki + 256]) @ np.abs(qw[ki : ki + 256])
                        ) * align
                        max_weight = (
                            np.abs(qw[ki : ki + 256])
                            .reshape(256, -1, 128)
                            .max(axis=(0, 2))
                        )
                        cheap_units += (
                            np.abs(qa[:, ki : ki + 256]).sum(axis=1)[:, None]
                            * max_weight[None, :]
                            * np.left_shift(
                                np.ones_like(exponent, dtype=np.int64),
                                exponent - lower_exp,
                            )
                        )
                    exact(
                        np.stack(integer_parts, axis=1),
                        values[f"{rounding}_integer_partials"],
                        "INT64 split partial differs",
                    )
                    partials = np.stack(float_parts, axis=1)
                    exact(
                        partials,
                        values[f"{rounding}_scaled_partials"],
                        "partial scale differs",
                    )
                    sums = np.add.accumulate(
                        np.concatenate(
                            [np.zeros((len(qa), 1, n), dtype=np.float32), partials],
                            axis=1,
                        ),
                        axis=1,
                        dtype=np.float32,
                    )[:, -1]
                    exact(
                        sums,
                        values[f"{rounding}_partial_fp32"],
                        "partial sequence differs",
                    )
                    ordered = np.empty_like(sums)
                    source32 = restored.astype(np.float32)
                    weight32 = receiving.astype(np.float32)
                    for row in range(len(qa)):
                        for ni in range(0, n, 128):
                            products = (
                                source32[row, :, None] * weight32[:, ni : ni + 128]
                            )
                            products = np.concatenate(
                                [
                                    np.zeros((1, products.shape[1]), dtype=np.float32),
                                    products,
                                ],
                                axis=0,
                            )
                            ordered[row, ni : ni + 128] = np.add.accumulate(
                                products, axis=0, dtype=np.float32
                            )[-1]
                    exact(
                        ordered,
                        values[f"{rounding}_ordered_fp32"],
                        "independent scan differs",
                    )
                    ideal = reference[f"w8-a8-{rounding}"]
                    exact(
                        ideal, values[f"{rounding}_ideal_fp64"], "ideal product changed"
                    )
                    ps = store(sums + weight_data["bias"])
                    os = store(ordered + weight_data["bias"])
                    ideal_store = store(
                        (ideal + weight_data["bias"].astype(np.float64)).astype(
                            np.float32
                        )
                    )
                    for label, actual in [
                        ("partial_bf16", ps),
                        ("ordered_bf16", os),
                        ("ideal_bf16", ideal_store),
                    ]:
                        exact(
                            actual,
                            values[f"{rounding}_{label}"],
                            "independent BF16 cast differs",
                        )
                    for label, a, b in [
                        ("fp32_partial_vs_ordered", sums, ordered),
                        ("fp32_partial_vs_ideal", sums, ideal),
                        ("fp32_ordered_vs_ideal", ordered, ideal),
                        ("bf16_partial_vs_ordered", ps, os),
                        ("bf16_partial_vs_ideal_store", ps, ideal_store),
                        ("bf16_ordered_vs_ideal_store", os, ideal_store),
                    ]:
                        require(
                            metrics(a, b) == call["comparisons"][rounding][label],
                            "saved metric changed",
                        )
                    require(
                        np.all(absolute_units <= np.repeat(cheap_units, 128, axis=1)),
                        "cheap bound not conservative",
                    )
                    row_result["rounding"][rounding] = {
                        "outputs": sums.size,
                        "canonical_integer_zero_sign_changes": signed_zero_changes,
                        "different_partial_vs_ordered": int(
                            np.count_nonzero(
                                sums.view(np.uint32) != ordered.view(np.uint32)
                            )
                        ),
                        "l1_certified_outputs": int(
                            np.count_nonzero(absolute_units <= 2**24)
                        ),
                        "cheap_certified_panels": int(
                            np.count_nonzero(cheap_units <= 2**24)
                        ),
                        "total_panels": cheap_units.size,
                        "max_l1_units": int(absolute_units.max()),
                        "max_cheap_units": int(cheap_units.max()),
                    }
                    certificate_arrays[f"{rounding}_l1_units"] = absolute_units
                    certificate_arrays[f"{rounding}_cheap_l1_units"] = cheap_units
                    checked["code_partial_values_checked"] += partials.size
                    checked["ordered_output_values_checked"] += ordered.size
                filename = f'certificate{len(checked["cases"]):03d}.npz'
                np.savez_compressed(out / filename, **certificate_arrays)
                row_result.update(arrays=filename, arrays_sha256=digest(out / filename))
                checked["cases"].append(row_result)
                checked["calls_checked"] += 1
                save_report(out / "report.json", checked)
                print("AUDIT", checked["calls_checked"], key, call["step"], flush=True)
        checked["status"] = "complete"
        save_report(out / "report.json", checked)
    except Exception as error:
        checked.update(
            status="failed",
            failure={"type": type(error).__name__, "message": str(error)},
        )
        save_report(out / "report.json", checked)
        raise


if __name__ == "__main__":
    main()
