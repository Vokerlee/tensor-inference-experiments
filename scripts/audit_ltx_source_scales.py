"""Independent local scale-control replay: exact scale tests and INT64 products.

Does not import candidate scale selection, source encoding or product modules.
Torch/safetensors read and widen checkpoint BF16 only. No target/full-task claim.
"""

from fractions import Fraction
import argparse
import json
from pathlib import Path

MAIN = Path(__file__).resolve().parents[1]

import numpy as np
import torch
from safetensors import safe_open
from array_evidence_audit import array_identity, digest, round_bf16
from experiment_evidence import local_checkpoint, save_report, source_provenance
from campaign_source_audit import verify_source
from projection_observer_evidence import indexed_calls, native_inputs, require_parents
from projection_probe_data import arrays as load
from fp8_reference_audit import integer_weight
from ltx_decoder_capture import REPOSITORY, REVISION


def require(value, message):
    if not value:
        raise ValueError(message)


def exact(a, b, message):
    require(
        a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(),
        message,
    )


def close(a, b, message):
    require(a.shape == b.shape and np.allclose(a, b, rtol=3e-12, atol=2e-14), message)


def normal_scale(value):
    require(
        np.isfinite(value) and value >= np.finfo(np.float32).tiny,
        "scale outside finite normal FP32 containment",
    )
    return value


def scale_for(maximum, fmt):
    require(
        fmt in ("pot", "dyadic3", "linear") and np.isfinite(maximum) and maximum >= 0,
        "finite nonnegative maximum and known format required",
    )
    if maximum == 0:
        return np.float32(1)
    ratio = Fraction(float(maximum)) / 127
    step = np.float32(float(ratio))
    if Fraction(float(step)) < ratio:
        step = np.nextafter(step, np.float32(np.inf))
    if fmt == "linear":
        return normal_scale(step)
    exponent = int(np.frexp(maximum)[1]) - 8
    while Fraction(2) ** exponent < ratio:
        exponent += 1
    if fmt == "pot":
        return normal_scale(np.float32(2.0**exponent))
    # Enumerate the tiny normalized mantissa codebook independently.
    candidates = [
        Fraction(m, 8) * Fraction(2) ** e
        for e in (exponent - 1, exponent)
        for m in range(8, 16)
    ]
    return normal_scale(np.float32(float(min(v for v in candidates if v >= ratio))))


def validate_coverage(report, capture, probe):
    """Reject omitted, repeated or invented calls within the declared selection."""
    settings = report["settings"]
    require(
        settings["group"] == 256
        and settings["panel"] == 128
        and settings["formats"] == ["pot", "dyadic3", "linear"],
        "unsupported scale-format geometry or inventory",
    )
    blocks = settings["blocks"]
    available = {w["block"] for w in probe["weights"]}
    require(
        blocks
        and all(isinstance(b, int) and not isinstance(b, bool) for b in blocks)
        and blocks == sorted(set(blocks))
        and set(blocks) <= available,
        "invalid declared block selection",
    )
    expected_weights = {
        w["checkpoint_key"] for w in probe["weights"] if w["block"] in blocks
    }
    actual_weights = [w["checkpoint_key"] for w in report["weights"]]
    require(
        len(actual_weights) == len(set(actual_weights))
        and set(actual_weights) == expected_weights,
        "selected weight coverage differs",
    )
    native = indexed_calls(capture)
    selected = indexed_calls(report)
    require(
        set(selected) == {key for key in native if key[0] in expected_weights},
        "selected call coverage differs",
    )
    for key, call in selected.items():
        require(
            all(call[name] == native[key][name] for name in ("block", "operation")),
            "native call labels differ",
        )


def run(args):
    torch.set_num_threads(args.threads)
    evidence, capture_root = args.evidence, args.capture
    capture, probe = native_inputs(capture_root, args.probe, args.probe_audit)
    report = json.loads((evidence / "report.json").read_text())
    require(report["status"] == "complete", "complete evidence required")
    require_parents(report, capture=capture_root, probe=args.probe)
    require(
        report["probe_audit_sha256"] == digest(args.probe_audit / "report.json"),
        "probe audit changed",
    )
    validate_coverage(report, capture, probe)
    verify_source(report, MAIN)
    require(
        report["producer_sha256"]
        == report["source_sha256"]["probe_ltx_source_scales.py"],
        "producer fingerprint differs",
    )
    checkpoint = local_checkpoint(REPOSITORY, REVISION, args.checkpoint)
    mapping = json.loads(
        (
            checkpoint / "transformer/diffusion_pytorch_model.safetensors.index.json"
        ).read_text()
    )["weight_map"]
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    checked = dict(
        status="running",
        scope=__doc__,
        auditor_sha256=digest(Path(__file__)),
        **source_provenance(
            MAIN,
            (
                "audit_ltx_source_scales.py",
                "array_evidence_audit.py",
                "campaign_source_audit.py",
                "experiment_evidence.py",
                "projection_observer_evidence.py",
                "projection_probe_data.py",
                "fp8_reference_audit.py",
                "ltx_decoder_capture.py",
            ),
        ),
        evidence_report_sha256=digest(evidence / "report.json"),
        weights_checked=0,
        calls_checked=0,
        rows_checked=0,
        source_values_checked=0,
        scale_values_checked=0,
        integer_partial_values_checked=0,
        output_values_checked=0,
        limitations=[
            "Selected saved native calls, no complete changed generation",
            "Exact INT64 partials and explicit FP32 rescale model, not actual GPU/target instructions",
            "FP64 research products and paired local error are not energy/task quality",
        ],
    )
    target = out / "report.json"
    save_report(target, checked)
    calls = indexed_calls(capture)
    try:
        for entry in report["weights"]:
            key = entry["checkpoint_key"]
            with safe_open(
                checkpoint / "transformer" / mapping[key], framework="pt", device="cpu"
            ) as reader:
                native = reader.get_tensor(key).float().numpy()
            require(
                array_identity(native) == entry["native_identity"],
                "native identity differs",
            )
            fixed = integer_weight(native).T
            require(
                array_identity(fixed) == entry["fixed_identity"],
                "fixed identity differs",
            )
            weights = load(evidence, entry)
            k, n = fixed.shape
            expected_exponents = np.empty(
                ((k + 255) // 256, (n + 127) // 128), dtype=np.int16
            )
            for g, start in enumerate(range(0, k, 256)):
                for panel, left in enumerate(range(0, n, 128)):
                    maximum = np.max(
                        np.abs(native[left : left + 128, start : start + 256])
                    )
                    step = scale_for(maximum, "pot")
                    expected_exponents[g, panel] = int(np.frexp(step)[1]) - 1
            exact(
                expected_exponents,
                weights["weight_exponents"],
                "weight exponents differ",
            )
            bias_key = key.removesuffix("weight") + "bias"
            if bias_key in mapping:
                with safe_open(
                    checkpoint / "transformer" / mapping[bias_key],
                    framework="pt",
                    device="cpu",
                ) as reader:
                    expected_bias = reader.get_tensor(bias_key).float().numpy()
            else:
                expected_bias = np.zeros(n, dtype=np.float32)
            exact(expected_bias, weights["bias"], "checkpoint bias differs")
            sw = np.repeat(
                np.exp2(weights["weight_exponents"].astype(np.float32)), 128, axis=1
            )[:, :n]
            qw = np.empty((k, n), dtype=np.int64)
            for g, start in enumerate(range(0, k, 256)):
                qw[start : start + 256] = np.rint(
                    fixed[start : start + 256] / sw[g]
                ).astype(np.int64)
            require(
                array_identity(qw.astype(np.int32)) == entry["codes_identity"],
                "weight codes differ",
            )
            for call in [c for c in report["calls"] if c["checkpoint_key"] == key]:
                inputs = load(capture_root, calls[key, call["step"]])
                saved = load(evidence, call)
                require(
                    np.isfinite(inputs["source_rows"]).all()
                    and np.isfinite(inputs["gate_rows"]).all()
                    and np.isfinite(inputs["skip_rows"]).all(),
                    "finite source, gate and residual required",
                )
                x = inputs["source_rows"]
                gate = inputs["gate_rows"].astype(np.float64)
                residual = inputs["skip_rows"].astype(np.float64)
                fixed_reference = x.astype(np.float64) @ fixed
                native_reference = x.astype(np.float64) @ native.T.astype(np.float64)
                close(
                    saved["reference_fixed"], fixed_reference, "fixed reference differs"
                )
                close(
                    saved["reference_native"],
                    native_reference,
                    "native reference differs",
                )
                for fmt in report["settings"]["formats"]:
                    padded = np.pad(x, ((0, 0), (0, (-k) % 256))).reshape(
                        len(x), -1, 256
                    )
                    scales = np.empty(padded.shape[:2], dtype=np.float32)
                    for row in range(len(x)):
                        for g in range(scales.shape[1]):
                            scales[row, g] = scale_for(
                                np.max(np.abs(padded[row, g])), fmt
                            )
                    exact(
                        scales,
                        saved[f"{fmt}_source_scales"],
                        "independent scale differs",
                    )
                    active = np.max(np.abs(padded), axis=-1) > 0
                    exact(active, saved[f"{fmt}_source_active"], "activity differs")
                    normalized = np.divide(padded, scales[..., None], dtype=np.float32)
                    require(
                        np.isfinite(normalized).all()
                        and (np.abs(normalized) <= 127).all(),
                        "source codes outside contained INT8",
                    )
                    codes = np.rint(normalized).astype(np.int8)
                    exact(codes, saved[f"{fmt}_source_codes"], "codes differ")
                    ideal = (
                        codes.astype(np.float64) * scales[..., None].astype(np.float64)
                    ).reshape(len(x), -1)[:, :k]
                    exact(ideal, saved[f"{fmt}_source_ideal"], "ideal grid differs")
                    stored = round_bf16(
                        np.multiply(
                            codes.astype(np.float32),
                            scales[..., None],
                            dtype=np.float32,
                        ).reshape(len(x), -1)[:, :k]
                    )
                    exact(
                        stored,
                        saved[f"{fmt}_source_stored"],
                        "BF16 reconstruction differs",
                    )
                    ideal_output = ideal @ fixed
                    stored_output = stored.astype(np.float64) @ fixed
                    close(
                        ideal_output,
                        saved[f"{fmt}_ideal_output"],
                        "ideal product differs",
                    )
                    close(
                        stored_output,
                        saved[f"{fmt}_stored_output"],
                        "stored product differs",
                    )
                    accumulator = np.zeros((len(x), n), dtype=np.float32)
                    for g, start in enumerate(range(0, k, 256)):
                        partial = (
                            codes[:, g, : min(256, k - start)].astype(np.int64)
                            @ qw[start : start + 256]
                        )
                        exact(
                            partial.astype(np.int32),
                            saved[f"{fmt}_integer_partials"][g],
                            "INT64 partial differs",
                        )
                        scaled = np.multiply(
                            partial.astype(np.float32),
                            scales[:, g, None],
                            dtype=np.float32,
                        )
                        scaled = np.multiply(scaled, sw[g, None, :], dtype=np.float32)
                        accumulator = np.add(accumulator, scaled, dtype=np.float32)
                        checked["integer_partial_values_checked"] += partial.size
                    exact(
                        accumulator,
                        saved[f"{fmt}_integer_fp32"],
                        "FP32 rescale/order differs",
                    )
                    final = round_bf16(
                        np.add(accumulator, weights["bias"][None, :], dtype=np.float32)
                    )
                    exact(
                        final, saved[f"{fmt}_integer_final"], "final bias/store differs"
                    )
                    reference = round_bf16(
                        (fixed_reference + weights["bias"]).astype(np.float32)
                    )
                    if fmt == "pot":
                        old = round_bf16(
                            np.multiply(
                                np.rint(normalized), scales[..., None], dtype=np.float32
                            ).reshape(len(x), -1)[:, :k]
                        )
                        exact(
                            old,
                            saved["old_pot_source"],
                            "signed-zero POT reference differs",
                        )
                        close(
                            old.astype(np.float64) @ fixed,
                            saved["old_pot_output"],
                            "old POT output differs",
                        )
                        signs = int(
                            np.count_nonzero(
                                (stored == 0)
                                & (old == 0)
                                & (stored.view(np.uint32) != old.view(np.uint32))
                            )
                        )
                    else:
                        signs = None
                    require(
                        call["metrics"][fmt]["source_zero_sign_changes"] == signs,
                        "zero-sign metric differs",
                    )
                    ideal_final = round_bf16(
                        (ideal_output + weights["bias"]).astype(np.float32)
                    )
                    require(
                        call["metrics"][fmt]["integer_store_difference_values"]
                        == int(
                            np.count_nonzero(
                                final.view(np.uint32) != ideal_final.view(np.uint32)
                            )
                        ),
                        "integer store metric differs",
                    )
                    expected = {
                        "source_sse": np.sum(
                            (x.astype(np.float64) - ideal) ** 2, axis=1
                        ),
                        "source_store_sse": np.sum(
                            (stored.astype(np.float64) - ideal) ** 2, axis=1
                        ),
                        "ideal_activation_error": np.sum(
                            ((ideal_output - fixed_reference) * gate) ** 2, axis=1
                        ),
                        "stored_activation_error": np.sum(
                            ((stored_output - fixed_reference) * gate) ** 2, axis=1
                        ),
                        "stored_total_error": np.sum(
                            ((stored_output - native_reference) * gate) ** 2, axis=1
                        ),
                        "ideal_total_error": np.sum(
                            ((ideal_output - native_reference) * gate) ** 2, axis=1
                        ),
                        "integer_arithmetic_error": np.sum(
                            (accumulator.astype(np.float64) - ideal_output) ** 2, axis=1
                        ),
                        "integer_stored_activation_error": np.sum(
                            ((final.astype(np.float64) - reference) * gate) ** 2, axis=1
                        ),
                        "residual_squared": np.sum(residual**2, axis=1),
                    }
                    for name, value in expected.items():
                        close(
                            value,
                            np.array(call["metrics"][fmt][name]),
                            "metric differs: " + name,
                        )
                    checked["source_values_checked"] += x.size
                    checked["scale_values_checked"] += scales.size
                    checked["output_values_checked"] += final.size
                checked["rows_checked"] += len(x)
                checked["calls_checked"] += 1
                save_report(target, checked)
            checked["weights_checked"] += 1
            save_report(target, checked)
        require(checked["rows_checked"] == report["rows"], "row aggregate differs")
        checked["status"] = "complete"
        save_report(target, checked)
        print(json.dumps(checked), flush=True)
    except Exception as error:
        checked.update(status="failed", error=repr(error))
        save_report(target, checked)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evidence", "capture", "probe", "probe-audit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    run(args)


if __name__ == "__main__":
    main()
