"""Fresh independent replay of BF16-retained, post-GRN integer baselines.

The producer encoding/weight helpers and Torch integer oracle are not imported.
Retained BF16 is rebuilt by integer RNE, POT codes independently reconstructed,
and every integer result checked by exact FP64 dots then explicit FP32 steps.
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

from array_evidence_audit import array_identity, digest, round_bf16
from audit_grn_gain_placement import check_metrics, integer_product, prepare
from experiment_evidence import local_checkpoint, save_report, source_provenance
from spatial_grn_replay import binary


ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def check(capture_path, candidate_path):
    capture, candidate = (
        json.loads(p.read_text()) for p in (capture_path, candidate_path)
    )
    assert capture["status"] == candidate["status"] == "complete"
    assert not capture["experiments"]["dirty"] and not candidate["experiments"]["dirty"]
    assert 0 < len(capture["calls"]) == len(candidate["calls"])
    assert candidate["parent"] == dict(
        report=str(capture_path.resolve().relative_to(ROOT)),
        sha256=digest(capture_path),
    )
    checkpoint = local_checkpoint(
        capture["checkpoint"]["repository"], capture["checkpoint"]["revision"]
    )
    assert (
        digest(checkpoint / "model.safetensors")
        == capture["checkpoint"]["files_sha256"]["model.safetensors"]
    )
    rows = []
    with safe_open(checkpoint / "model.safetensors", framework="np") as weights:
        for original, row in zip(capture["calls"], candidate["calls"], strict=True):
            assert original["layer"] == row["layer"]
            paths = [ROOT / value["arrays"] for value in (original, row)]
            assert all(
                digest(path) == value["arrays_sha256"]
                for path, value in zip(paths, (original, row), strict=True)
            )
            with np.load(paths[0], allow_pickle=False) as data, np.load(
                paths[1], allow_pickle=False
            ) as saved:
                x, gamma, beta, normalized = (
                    data[key] for key in ("source", "gamma", "beta", "original_n")
                )
                receiver = row["layer"].replace(".grn", ".fc2")
                q, s, w = prepare(weights.get_tensor(receiver + ".weight"))
                bias = weights.get_tensor(receiver + ".bias")
                layer = GlobalResponseNorm(x.shape[-1], eps=original["eps"])
                layer.weight.copy_(torch.from_numpy(gamma))
                layer.bias.copy_(torch.from_numpy(beta))
                native = layer(torch.from_numpy(x))
                assert (
                    array_identity(native.numpy()) == original["native_output_identity"]
                )
                reference = functional.linear(
                    native, torch.from_numpy(w), torch.from_numpy(bias)
                ).numpy()
                assert array_identity(reference) == row["fixed_reference_identity"]
                retained = round_bf16(x)
                assert array_identity(retained) == row["retained_source_identity"]
                v = torch.from_numpy(retained)
                normalized_bf16 = (
                    v
                    + torch.addcmul(
                        torch.from_numpy(beta),
                        torch.from_numpy(gamma),
                        v * torch.from_numpy(normalized),
                    )
                ).numpy()
                assert (
                    array_identity(normalized_bf16) == row["normalized_bf16_identity"]
                )
                assert row["retained_before_norm_bytes"] == x.size * 2
                assert row["original_norm_statistic_bytes"] == x.shape[-1] * 4
                assert {c["case"] for c in row["cases"]} == {
                    "post5",
                    "post6",
                    "post8",
                } and len(row["cases"]) == 3
                for case in row["cases"]:
                    bits = int(case["case"][-1])
                    _, codes, exp = binary(normalized_bf16, bits)
                    assert (
                        array_identity(codes) == case["code_identity"]
                        and array_identity(exp) == case["exponent_identity"]
                    )
                    result = (
                        integer_product(codes, exp, q, s).reshape(
                            *x.shape[:-1], len(bias)
                        )
                        + bias
                    )
                    assert array_identity(result) == case["output_identity"]
                    delta = check_metrics(
                        result, reference, case["versus_fixed_weight"]
                    )
                    np.testing.assert_array_equal(
                        np.square(delta).sum(-1),
                        saved[case["case"] + "-row_squared_error"],
                    )
                    np.testing.assert_array_equal(
                        np.square(delta).sum((0, 1, 2)),
                        saved[case["case"] + "-channel_squared_error"],
                    )
                    m, c = int(np.prod(x.shape[:-1])), x.shape[-1]
                    expected_bytes = sum(
                        ((m * (2 + (length * bits + 7) // 8) + 63) // 64) * 64
                        for length in (
                            min(256, c - start) for start in range(0, c, 256)
                        )
                    )
                    assert case["potential_stored_postnorm_bytes"] == expected_bytes
                    assert case["receiving_math_macs"] == m * c * len(bias)
                rows.append(
                    dict(
                        layer=row["layer"],
                        cases=3,
                        all_integer_outputs_byte_identical=True,
                        row_channel_errors_identical=True,
                    )
                )
                print(row["layer"], "post baselines audited", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("capture", "candidate", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "audit_grn_gain_placement.py",
            "spatial_grn_replay.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    checked = check(args.capture, args.candidate)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            parents=[
                dict(report=str(p.resolve().relative_to(ROOT)), sha256=digest(p))
                for p in (args.capture, args.candidate)
            ],
            checked=checked,
            cases=sum(r["cases"] for r in checked),
            maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        ),
    )


if __name__ == "__main__":
    main()
