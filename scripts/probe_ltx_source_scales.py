"""Compare current-group POT, dyadic3 and linear INT8 source scale controls.

Defaults to the first and last captured blocks. Includes separate ideal-grid,
BF16 operand-surrogate, and declared integer-partial arithmetic controls. No
GPU timing, target energy or full changed-generator quality is measured.
"""

import argparse
import json
from pathlib import Path

MAIN = Path(__file__).resolve().parents[1]

import numpy as np
import torch
from safetensors import safe_open

from array_evidence_audit import array_identity, digest, round_bf16
from experiment_evidence import local_checkpoint, save_report, source_provenance
from ltx_decoder_capture import REPOSITORY, REVISION
from projection_observer_evidence import native_inputs
from projection_probe_data import arrays, fixed_weight
from projection_risk_torch import encode as old_encode, source_grid
from projection_scale_formats import encode_source

FORMATS = ("pot", "dyadic3", "linear")


def run(args):
    torch.set_num_threads(args.threads)
    cap_root, probe_root, audit_root = args.capture, args.probe, args.probe_audit
    capture, probe = native_inputs(cap_root, probe_root, audit_root)
    available = {w["block"] for w in probe["weights"]}
    blocks = (
        {min(available), max(available)} if args.blocks is None else set(args.blocks)
    )
    if not blocks or not blocks <= available:
        raise ValueError("requested blocks must be present in the audited probe")
    selected = [w for w in probe["weights"] if w["block"] in blocks]
    checkpoint = local_checkpoint(REPOSITORY, REVISION, args.checkpoint)
    mapping = json.loads(
        (
            checkpoint / "transformer/diffusion_pytorch_model.safetensors.index.json"
        ).read_text()
    )["weight_map"]
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        scope=__doc__,
        producer_sha256=digest(Path(__file__)),
        **source_provenance(
            MAIN,
            (
                "probe_ltx_source_scales.py",
                "projection_scale_formats.py",
                "block_scale_formats.py",
                "projection_probe_data.py",
                "projection_observer_evidence.py",
                "projection_risk_torch.py",
                "array_evidence_audit.py",
                "experiment_evidence.py",
            ),
        ),
        capture_report_sha256=digest(cap_root / "report.json"),
        probe_report_sha256=digest(probe_root / "report.json"),
        probe_audit_sha256=digest(audit_root / "report.json"),
        settings=dict(
            group=256,
            panel=128,
            formats=FORMATS,
            blocks=sorted(blocks),
            arithmetic="signed INT32 K256 partial; FP32 multiply by source scale then POT weight scale; ascending FP32 K-group sum; bias add and BF16 store",
        ),
        weights=[],
        calls=[],
        rows=0,
        limitations=[
            "Selected saved native rows, not a modified whole trajectory",
            "FP64 extra products are offline research controls, not deployed extra GEMMs",
            "Declared integer partial arithmetic is a local model, not the current CUTLASS/GPU or unspecified target arithmetic",
            "General-scale decoding adds arithmetic and metadata; equal operand width does not mean equal physical cost",
            "No activation calibration, target cycles/energy or new scale-format algorithm claimed",
        ],
    )
    target = out / "report.json"
    save_report(target, report)
    try:
        for entry in selected:
            key = entry["checkpoint_key"]
            with safe_open(
                checkpoint / "transformer" / mapping[key], framework="pt", device="cpu"
            ) as reader:
                original = reader.get_tensor(key).float().numpy()
            assert array_identity(original) == entry["native_weight_identity"]
            native = original.astype(np.float64).T.copy()
            fixed, exponents = fixed_weight(native)
            assert array_identity(fixed) == entry["fixed_weight_identity"]
            k, n = fixed.shape
            sw = np.repeat(np.exp2(exponents.astype(np.float32)), 128, axis=1)[:, :n]
            qw = np.empty((k, n), dtype=np.int32)
            for g, start in enumerate(range(0, k, 256)):
                qw[start : start + 256] = np.rint(
                    fixed[start : start + 256] / sw[g]
                ).astype(np.int32)
            bias_key = key.removesuffix("weight") + "bias"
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
            np.savez_compressed(out / filename, weight_exponents=exponents, bias=bias)
            report["weights"].append(
                dict(
                    checkpoint_key=key,
                    native_identity=array_identity(original),
                    fixed_identity=array_identity(fixed),
                    codes_identity=array_identity(qw),
                    arrays=filename,
                    arrays_sha256=digest(out / filename),
                )
            )
            for call in [c for c in capture["calls"] if c["checkpoint_key"] == key]:
                inputs = arrays(cap_root, call)
                source = inputs["source_rows"]
                gates = inputs["gate_rows"].astype(np.float64)
                residual = inputs["skip_rows"].astype(np.float64)
                x = torch.from_numpy(source).bfloat16()
                assert x.float().numpy().tobytes() == source.tobytes()
                fixed_reference = source.astype(np.float64) @ fixed
                native_reference = source.astype(np.float64) @ native
                old_scale, _ = source_grid(x)
                old = old_encode(x, old_scale, rounding="rne").float().numpy()
                old_output = old.astype(np.float64) @ fixed
                payload = dict(
                    reference_fixed=fixed_reference,
                    reference_native=native_reference,
                    old_pot_source=old,
                    old_pot_output=old_output,
                )
                metrics = {}
                norm = np.sum(residual**2, axis=1)
                for fmt in FORMATS:
                    restored, scale, active, codes = encode_source(
                        x, format=fmt, return_codes=True
                    )
                    stored = restored.float().numpy()
                    scales = scale.numpy()
                    q = codes.numpy()
                    a = active.numpy()
                    ideal = (
                        q.astype(np.float64) * scales[..., None].astype(np.float64)
                    ).reshape(len(source), -1)[:, :k]
                    out_stored = stored.astype(np.float64) @ fixed
                    out_ideal = ideal @ fixed
                    partials = []
                    accumulator = np.zeros((len(source), n), dtype=np.float32)
                    for g, start in enumerate(range(0, k, 256)):
                        partial = (
                            q[:, g, : min(256, k - start)].astype(np.int32)
                            @ qw[start : start + 256]
                        )
                        assert np.max(np.abs(partial)) <= 256 * 127**2
                        scaled = np.multiply(
                            partial.astype(np.float32),
                            scales[:, g, None],
                            dtype=np.float32,
                        )
                        scaled = np.multiply(scaled, sw[g, None, :], dtype=np.float32)
                        accumulator = np.add(accumulator, scaled, dtype=np.float32)
                        partials.append(partial)
                    final = round_bf16(
                        np.add(accumulator, bias[None, :], dtype=np.float32)
                    )
                    ideal_final = round_bf16((out_ideal + bias).astype(np.float32))
                    fixed_final = round_bf16(
                        (fixed_reference + bias).astype(np.float32)
                    )
                    error = source.astype(np.float64) - ideal
                    source_store = stored.astype(np.float64) - ideal
                    metrics[fmt] = dict(
                        source_sse=np.sum(error**2, axis=1).tolist(),
                        source_store_sse=np.sum(source_store**2, axis=1).tolist(),
                        source_zero_sign_changes=(
                            int(
                                np.count_nonzero(
                                    (stored == 0)
                                    & (old == 0)
                                    & (stored.view(np.uint32) != old.view(np.uint32))
                                )
                            )
                            if fmt == "pot"
                            else None
                        ),
                        ideal_activation_error=np.sum(
                            ((out_ideal - fixed_reference) * gates) ** 2, axis=1
                        ).tolist(),
                        stored_activation_error=np.sum(
                            ((out_stored - fixed_reference) * gates) ** 2, axis=1
                        ).tolist(),
                        stored_total_error=np.sum(
                            ((out_stored - native_reference) * gates) ** 2, axis=1
                        ).tolist(),
                        ideal_total_error=np.sum(
                            ((out_ideal - native_reference) * gates) ** 2, axis=1
                        ).tolist(),
                        integer_arithmetic_error=np.sum(
                            (accumulator.astype(np.float64) - out_ideal) ** 2, axis=1
                        ).tolist(),
                        integer_store_difference_values=int(
                            np.count_nonzero(
                                final.view(np.uint32) != ideal_final.view(np.uint32)
                            )
                        ),
                        integer_stored_activation_error=np.sum(
                            ((final.astype(np.float64) - fixed_final) * gates) ** 2,
                            axis=1,
                        ).tolist(),
                        residual_squared=norm.tolist(),
                    )
                    payload.update(
                        {
                            f"{fmt}_source_stored": stored,
                            f"{fmt}_source_ideal": ideal,
                            f"{fmt}_source_scales": scales,
                            f"{fmt}_source_active": a,
                            f"{fmt}_source_codes": q,
                            f"{fmt}_stored_output": out_stored,
                            f"{fmt}_ideal_output": out_ideal,
                            f"{fmt}_integer_partials": np.stack(partials),
                            f"{fmt}_integer_fp32": accumulator,
                            f"{fmt}_integer_final": final,
                        }
                    )
                    if fmt == "pot":
                        assert np.array_equal(stored, old)
                        assert out_stored.tobytes() == old_output.tobytes()
                filename = f"call{len(report['calls']):03d}.npz"
                np.savez_compressed(out / filename, **payload)
                report["calls"].append(
                    dict(
                        checkpoint_key=key,
                        step=call["step"],
                        block=call["block"],
                        operation=call["operation"],
                        arrays=filename,
                        arrays_sha256=digest(out / filename),
                        metrics=metrics,
                    )
                )
                report["rows"] += len(source)
                save_report(target, report)
            print("WEIGHT", key, "calls", len(report["calls"]), flush=True)
        report["status"] = "complete"
        save_report(target, report)
        print(
            json.dumps(
                {
                    fmt: {
                        metric: sum(
                            sum(c["metrics"][fmt][metric]) for c in report["calls"]
                        )
                        for metric in (
                            "source_sse",
                            "source_store_sse",
                            "ideal_activation_error",
                            "stored_activation_error",
                            "stored_total_error",
                            "ideal_total_error",
                            "integer_arithmetic_error",
                            "integer_stored_activation_error",
                        )
                    }
                    for fmt in FORMATS
                }
            ),
            flush=True,
        )
    except Exception as error:
        report.update(status="failed", error=repr(error))
        save_report(target, report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "probe", "probe-audit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--blocks", nargs="+", type=int)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    run(args)


if __name__ == "__main__":
    main()
