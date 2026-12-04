"""Compare live GRN channel-gain placement using actual CPU integer products.

Each local case starts from the same captured native input. Prior early-source
modes are replayed unchanged, not selected using receiver outputs or labels.
Static W8 is the shared reference; weight-side gains require a second, current
weight quantization. No whole-network quality or hardware timing is measured.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np
from safetensors import safe_open
from timm.layers.grn import GlobalResponseNorm
import torch
import torch.nn.functional as functional

from array_evidence_audit import array_identity, digest
from experiment_evidence import local_checkpoint, save_report, source_provenance
from grn_gain_placement import CASES, operands, receive, source, weight
from spatial_norm_transport import basis, constant


ROOT = Path(__file__).resolve().parents[1]


def metrics(actual, reference):
    error = actual.astype(np.float64) - reference.astype(np.float64)
    squared, energy = float(np.square(error).sum()), float(
        np.square(reference.astype(np.float64)).sum()
    )
    return dict(
        relative_l2=float(np.sqrt(squared / energy)) if energy else None,
        squared_error=squared,
        reference_energy=energy,
        maximum_absolute_error=float(np.abs(error).max()),
    )


@torch.inference_mode()
def run(capture_path, transport_path, output):
    capture, parent = (
        json.loads(p.read_text()) for p in (capture_path, transport_path)
    )
    assert capture["status"] == parent["status"] == "complete"
    assert 0 < len(capture["calls"]) == len(parent["calls"])
    assert parent["parent"]["sha256"] == digest(capture_path)
    checkpoint = local_checkpoint(
        capture["checkpoint"]["repository"], capture["checkpoint"]["revision"]
    )
    assert (
        digest(checkpoint / "model.safetensors")
        == capture["checkpoint"]["files_sha256"]["model.safetensors"]
    )
    calls = []
    with safe_open(
        checkpoint / "model.safetensors", framework="np"
    ) as checkpoint_weights:
        for captured, previous in zip(capture["calls"], parent["calls"], strict=True):
            assert captured["layer"] == previous["layer"]
            original, statistics = (ROOT / r["arrays"] for r in (captured, previous))
            assert digest(original) == captured["arrays_sha256"]
            assert digest(statistics) == previous["arrays_sha256"]
            with np.load(original, allow_pickle=False) as data, np.load(
                statistics, allow_pickle=False
            ) as trace:
                x, gamma, beta, normalized = (
                    data[k] for k in ("source", "gamma", "beta", "original_n")
                )
                name = captured["layer"].replace(".grn", ".fc2")
                native_weight = checkpoint_weights.get_tensor(name + ".weight")
                bias = checkpoint_weights.get_tensor(name + ".bias")
                fixed = weight(native_weight)
                gain = (1 + gamma * normalized).reshape(-1)
                dynamic = weight(fixed.values * gain)
                layer = GlobalResponseNorm(x.shape[-1], eps=captured["eps"])
                layer.weight.copy_(torch.from_numpy(gamma))
                layer.bias.copy_(torch.from_numpy(beta))
                native_norm = layer(torch.from_numpy(x))
                assert (
                    array_identity(native_norm.numpy())
                    == captured["native_output_identity"]
                )
                reference = functional.linear(
                    native_norm, torch.from_numpy(fixed.values), torch.from_numpy(bias)
                ).numpy()
                native_reference = functional.linear(
                    native_norm, torch.from_numpy(native_weight), torch.from_numpy(bias)
                ).numpy()
                # This fixed projection is weight preparation, NOT another
                # runtime receiver matmul for policy or mode selection.
                offset = functional.linear(
                    torch.from_numpy(beta),
                    torch.from_numpy(fixed.values),
                    torch.from_numpy(bias),
                ).numpy()
                collapsed = (
                    functional.linear(
                        torch.from_numpy(x * gain), torch.from_numpy(fixed.values)
                    ).numpy()
                    + offset
                )
                prepared = {"activation": fixed.integer(), "weight": dynamic.integer()}
                saved = dict(
                    gain=gain,
                    offset=offset,
                    fixed_codes=fixed.codes,
                    fixed_steps=fixed.steps,
                    dynamic_codes=dynamic.codes,
                    dynamic_steps=dynamic.steps,
                )
                cases = []
                for case in CASES:
                    encoded = source(
                        x, case, trace[case + "-widths"] if "joint" in case else None
                    )
                    values = encoded.values()
                    b = (
                        constant(x.shape)
                        if encoded.transformed
                        else np.ones((*x.shape[:-1], 1), np.float32)
                    )
                    v = torch.from_numpy(values)
                    ordered = (
                        v
                        + torch.addcmul(
                            torch.from_numpy(b * beta),
                            torch.from_numpy(gamma),
                            v * torch.from_numpy(normalized),
                        )
                    ).numpy()
                    if encoded.transformed:
                        ordered = basis(ordered, inverse=True)
                    old = next(r for r in previous["cases"] if r["case"] == case)
                    assert (
                        array_identity(ordered)
                        == old["metrics"]["reconstructed_output_identity"]
                    )
                    for placement in ("activation", "weight"):
                        codes, exponents = operands(encoded, gain, placement)
                        result = receive(
                            encoded, codes, exponents, prepared[placement], offset
                        )
                        key = case + "-" + placement
                        delta = result.astype(np.float64) - reference.astype(np.float64)
                        saved[key + "-row_squared_error"] = np.square(delta).sum(-1)
                        saved[key + "-channel_squared_error"] = np.square(delta).sum(
                            (0, 1, 2)
                        )
                        cases.append(
                            dict(
                                case=case,
                                placement=placement,
                                output_identity=array_identity(result),
                                code_identity=array_identity(codes),
                                exponent_identity=array_identity(exponents),
                                versus_fixed_weight=metrics(result, reference),
                                versus_native_weight=metrics(result, native_reference),
                                stored_source_bytes=old["storage_bytes"],
                                rows=len(encoded.widths),
                                retained_rows=int(encoded.active.sum()),
                                receiving_math_macs=int(encoded.active.sum())
                                * x.shape[-1]
                                * len(bias),
                                current_gain_scalar_multiplications=(
                                    int(encoded.active.sum()) * x.shape[-1]
                                    if placement == "activation"
                                    else int(native_weight.size)
                                ),
                                current_activation_quantized_values=(
                                    int(encoded.active.sum()) * x.shape[-1]
                                    if placement == "activation"
                                    else 0
                                ),
                                current_weight_quantized_values=(
                                    int(native_weight.size)
                                    if placement == "weight"
                                    else 0
                                ),
                            )
                        )
                path = output / (captured["layer"] + ".npz")
                np.savez_compressed(path, **saved)
                m, c, n = int(np.prod(x.shape[:-1])), x.shape[-1], len(bias)
                padded_c, padded_n = (c + 255) // 256 * 256, (n + 127) // 128 * 128
                calls.append(
                    dict(
                        layer=captured["layer"],
                        shape=list(x.shape),
                        receiver_outputs=n,
                        gain_min=float(gain.min()),
                        gain_max=float(gain.max()),
                        m_over_n=m / n,
                        precompression_activation_gain_values=m * c,
                        current_weight_gain_values=c * n,
                        logical_fixed_weight_read_bytes=int(
                            fixed.codes.nbytes + fixed.steps.nbytes
                        ),
                        prepared_integer_weight_bytes=padded_n * padded_c
                        + 4 * padded_n * (padded_c // 256),
                        original_norm_statistic_bytes=c * 4,
                        fixed_weight_only=metrics(reference, native_reference),
                        collapsed_real_affine_control=metrics(collapsed, reference),
                        dynamic_weight_error=metrics(
                            dynamic.values, fixed.values * gain
                        ),
                        fixed_reference_identity=array_identity(reference),
                        native_reference_identity=array_identity(native_reference),
                        arrays=str(path.relative_to(ROOT)),
                        arrays_sha256=digest(path),
                        cases=cases,
                    )
                )
                print(captured["layer"], "complete", flush=True)
    return calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--transport", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "grn_gain_placement.py",
            "cpu_int8_matrix.py",
            "linear_pair_storage.py",
            "shared_zero_cohorts.py",
            "spatial_norm_transport.py",
            "spatial_precision.py",
            "spatial_source_packet.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    calls = run(args.capture, args.transport, args.output)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            parents=[
                dict(report=str(p.resolve().relative_to(ROOT)), sha256=digest(p))
                for p in (args.capture, args.transport)
            ],
            settings=dict(
                group=256,
                output_panel=128,
                product_oracle="cpu-int8",
                gain_arithmetic="FP32 collapsed 1+gamma*n",
                static_beta_projection="original fixed W8, prepared once",
                original_norms_preserved=True,
                source_modes="unchanged parent trace; no receiver-error selection",
            ),
            calls=calls,
            maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            limitations=[
                "Local native inputs do not form a changed full network",
                "Stored source volume is not total transfers or peak buffer memory",
                "Dynamic weight recoding/programming is not priced by CPU runtime or scalar counts",
                "The oracle materializes decoder buffers and does not model a hardware fused schedule",
            ],
        ),
    )
    print(len(calls) * len(CASES) * 2, "integer receiving cases complete", flush=True)


if __name__ == "__main__":
    main()
