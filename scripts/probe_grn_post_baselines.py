"""BF16 retention before GRN followed by direct live integer quantization.

Original current norms are preserved, as in the early-source comparison. The
normalization and final quantization may be fused by a real implementation;
this materialized numerical oracle neither charges a free spill nor measures
target performance. Static W8 and local native inputs match the gain study.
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
from cpu_int8_matrix import linear
from experiment_evidence import local_checkpoint, save_report, source_provenance
from grn_gain_placement import binary, weight
from probe_grn_gain_placement import metrics
from profile_spatial_source_packets import dense_stream_bytes


ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def run(capture_path, output):
    capture = json.loads(capture_path.read_text())
    assert capture["status"] == "complete" and len(capture["calls"]) > 0
    checkpoint = local_checkpoint(
        capture["checkpoint"]["repository"], capture["checkpoint"]["revision"]
    )
    assert (
        digest(checkpoint / "model.safetensors")
        == capture["checkpoint"]["files_sha256"]["model.safetensors"]
    )
    rows = []
    with safe_open(checkpoint / "model.safetensors", framework="np") as weights:
        for captured in capture["calls"]:
            path = ROOT / captured["arrays"]
            assert digest(path) == captured["arrays_sha256"]
            with np.load(path, allow_pickle=False) as data:
                x, gamma, beta, normalized = (
                    data[k] for k in ("source", "gamma", "beta", "original_n")
                )
                receiver = captured["layer"].replace(".grn", ".fc2")
                fixed = weight(weights.get_tensor(receiver + ".weight"))
                bias = weights.get_tensor(receiver + ".bias")
                layer = GlobalResponseNorm(x.shape[-1], eps=captured["eps"])
                layer.weight.copy_(torch.from_numpy(gamma))
                layer.bias.copy_(torch.from_numpy(beta))
                native = layer(torch.from_numpy(x))
                assert (
                    array_identity(native.numpy()) == captured["native_output_identity"]
                )
                reference = functional.linear(
                    native, torch.from_numpy(fixed.values), torch.from_numpy(bias)
                ).numpy()
                retained = torch.from_numpy(x).to(torch.bfloat16).to(torch.float32)
                normalized_bf16 = retained + torch.addcmul(
                    torch.from_numpy(beta),
                    torch.from_numpy(gamma),
                    retained * torch.from_numpy(normalized),
                )
                prepared = fixed.integer()
                cases, arrays = [], {}
                for bits in (5, 6, 8):
                    codes, exponents = binary(normalized_bf16.numpy(), bits)
                    result = (
                        linear(codes, exponents, prepared)
                        .numpy()
                        .reshape(*x.shape[:-1], len(bias))
                        + bias
                    )
                    delta = result.astype(np.float64) - reference.astype(np.float64)
                    key = f"post{bits}"
                    arrays[key + "-row_squared_error"] = np.square(delta).sum(-1)
                    arrays[key + "-channel_squared_error"] = np.square(delta).sum(
                        (0, 1, 2)
                    )
                    cases.append(
                        dict(
                            case=key,
                            versus_fixed_weight=metrics(result, reference),
                            code_identity=array_identity(codes),
                            exponent_identity=array_identity(exponents),
                            output_identity=array_identity(result),
                            potential_stored_postnorm_bytes=dense_stream_bytes(
                                int(np.prod(x.shape[:-1])), x.shape[-1], bits
                            ),
                            receiving_math_macs=int(np.prod(x.shape[:-1]))
                            * x.shape[-1]
                            * len(bias),
                        )
                    )
                saved = output / (captured["layer"] + ".npz")
                np.savez_compressed(saved, **arrays)
                rows.append(
                    dict(
                        layer=captured["layer"],
                        shape=list(x.shape),
                        receiver_outputs=len(bias),
                        retained_before_norm_bytes=x.size * 2,
                        original_norm_statistic_bytes=x.shape[-1] * 4,
                        retained_source_identity=array_identity(retained.numpy()),
                        normalized_bf16_identity=array_identity(
                            normalized_bf16.numpy()
                        ),
                        fixed_reference_identity=array_identity(reference),
                        arrays=str(saved.relative_to(ROOT)),
                        arrays_sha256=digest(saved),
                        cases=cases,
                    )
                )
                print(captured["layer"], "post baselines complete", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "grn_gain_placement.py",
            "probe_grn_gain_placement.py",
            "cpu_int8_matrix.py",
            "linear_pair_storage.py",
            "shared_zero_cohorts.py",
            "spatial_norm_transport.py",
            "spatial_precision.py",
            "spatial_source_packet.py",
            "profile_spatial_source_packets.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    calls = run(args.capture, args.output)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            parent=dict(
                report=str(args.capture.resolve().relative_to(ROOT)),
                sha256=digest(args.capture),
            ),
            settings=dict(
                retention="BF16 before global norm barrier",
                original_norms_preserved=True,
                post_quantization="direct per-row/K256 POT signed5/6/8",
                product_oracle="cpu-int8",
                bias="receiver bias after integer product; GRN beta already in activation",
            ),
            calls=calls,
            maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
