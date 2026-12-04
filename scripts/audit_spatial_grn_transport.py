"""Independent local source/quantization/certificate and GRN artifact replay.

Does not import the source selector, basis producer or probe. The installed GRN
is the pinned native arithmetic reference. Haar steps and POT coding are replayed
separately; current integer budgets are rederived from captured source codes.
No changed full-network trajectory or hardware cost is established here.
"""

import argparse
import inspect
import json
from pathlib import Path
import resource

import numpy as np
from safetensors import safe_open
from timm.layers.grn import GlobalResponseNorm
import torch

from array_evidence_audit import array_identity, digest
from audit_spatial_source_packets import independent_cost
from experiment_evidence import local_checkpoint, save_report, source_provenance
from spatial_joint_audit import verify as verify_joint


ROOT = Path(__file__).resolve().parents[1]


from spatial_grn_replay import spatial, tiles, binary, moments


def assert_metrics(actual, record):
    delta = actual[0].astype(np.float64) - actual[1].astype(np.float64)
    squared, energy = float(np.square(delta).sum()), float(
        np.square(actual[1].astype(np.float64)).sum()
    )
    for name, value in (
        ("squared_error", squared),
        ("reference_energy", energy),
        ("relative_l2", np.sqrt(squared / energy)),
        ("maximum_absolute_error", np.abs(delta).max()),
    ):
        assert np.isclose(value, record[name], rtol=2e-10, atol=1e-13), name


def joint_certificate(data, name, shape):
    prefix = name + "-joint-"
    mapped = {
        "c-joint-" + k[len(prefix) :]: data[k]
        for k in data.files
        if k.startswith(prefix)
    }
    mapped.update(
        {
            "c-widths": data[name + "-widths"],
            "c-lower_coefficient_norm": data[name + "-lower_norm"],
            "c-upper_coefficient_error": data[name + "-upper_error"],
        }
    )
    evaluations = int(mapped["c-joint-evaluations"].sum())
    positive = int(mapped["c-joint-positive_evaluations"].sum())
    count = len(mapped["c-widths"])
    call = dict(
        shape=[*shape[1:], 128],
        source_allocator="joint",
        source_joint_protect_first=True,
        source_row_penalty_bytes=0,
        source_drop_admissions=0,
        source_order_comparators=0,
        trace_prefix="c",
        source_price_evaluations=evaluations,
        source_mode_score_comparisons=48 * evaluations,
        source_mode_score_adds=64 * evaluations,
        source_mode_error_shifts=64 * positive,
        source_mode_cost_shifts=4 * (evaluations - positive),
        source_budget_reduce_adds=15 * evaluations,
        source_boundary_admissions=15 * count,
        source_mode_score_key_bits=64,
    )
    return verify_joint(call, mapped, "energy-t" + name[-1], 4)


@torch.inference_mode()
def check(capture_path, probe_path):
    capture, probe = (json.loads(p.read_text()) for p in (capture_path, probe_path))
    assert capture["status"] == probe["status"] == "complete"
    assert not capture["experiments"]["dirty"] and not probe["experiments"]["dirty"]
    assert probe["parent"]["sha256"] == digest(capture_path)
    assert len(capture["calls"]) == len(probe["calls"]) == 18
    checkpoint = local_checkpoint(
        capture["checkpoint"]["repository"], capture["checkpoint"]["revision"]
    )
    assert (
        digest(checkpoint / "model.safetensors")
        == capture["checkpoint"]["files_sha256"]["model.safetensors"]
    )
    assert (
        digest(Path(inspect.getsourcefile(GlobalResponseNorm)))
        == probe["framework"]["grn_implementation_sha256"]
    )
    checked = packets = 0
    rows = []
    with safe_open(checkpoint / "model.safetensors", framework="np") as weights:
        for original, row in zip(capture["calls"], probe["calls"], strict=True):
            assert (
                original["layer"] == row["layer"] and original["shape"] == row["shape"]
            )
            source_path, stats_path = ROOT / original["arrays"], ROOT / row["arrays"]
            assert (
                digest(source_path) == original["arrays_sha256"]
                and digest(stats_path) == row["arrays_sha256"]
            )
            with np.load(source_path, allow_pickle=False) as source, np.load(
                stats_path, allow_pickle=False
            ) as data:
                x, gamma, beta, g, n = (
                    source[k]
                    for k in ("source", "gamma", "beta", "original_g", "original_n")
                )
                np.testing.assert_array_equal(
                    gamma, weights.get_tensor(row["layer"] + ".weight")
                )
                np.testing.assert_array_equal(
                    beta, weights.get_tensor(row["layer"] + ".bias")
                )
                receiving_shape = weights.get_slice(
                    row["layer"].replace(".grn", ".fc2") + ".weight"
                ).get_shape()
                layer = GlobalResponseNorm(x.shape[-1], eps=row["eps"])
                layer.weight.copy_(torch.from_numpy(gamma))
                layer.bias.copy_(torch.from_numpy(beta))
                reference = layer(torch.from_numpy(x)).numpy()
                assert array_identity(reference) == original["native_output_identity"]
                assert array_identity(x) == original["source_identity"]
                actual_g = torch.from_numpy(x).norm(p=2, dim=(1, 2), keepdim=True)
                assert actual_g.numpy().tobytes() == g.tobytes()
                assert (
                    actual_g / (actual_g.mean(-1, keepdim=True) + row["eps"])
                ).numpy().tobytes() == n.tobytes()
                assert x.shape[0] == 1
                v = spatial(x)
                _, fine, exponent, expected_errors, lower, units = moments(v)
                unit = np.ones((*x.shape[:-1], 1), np.float32)
                hh, ww = x.shape[1] // 4 * 4, x.shape[2] // 4 * 4
                unit[:, :hh, :ww] = 0
                unit[:, :hh:4, :ww:4] = 4
                gain = 1 + gamma.astype(np.float64) * n.astype(np.float64)
                np.testing.assert_array_equal(data["gain"], gain)
                target = spatial(reference)
                original_v = torch.from_numpy(v)
                bias_grid = torch.from_numpy(unit) * torch.from_numpy(beta)
                ordered = (
                    original_v
                    + torch.addcmul(
                        bias_grid,
                        torch.from_numpy(gamma),
                        original_v * torch.from_numpy(n),
                    )
                ).numpy()
                assert_metrics((ordered, target), row["ordered_unquantized"])
                collapsed = (
                    original_v * (1 + torch.from_numpy(gamma) * torch.from_numpy(n))
                    + bias_grid
                ).numpy()
                assert_metrics((collapsed, target), row["collapsed_unquantized"])
                vg = original_v.norm(p=2, dim=(1, 2), keepdim=True)
                vn = vg / (vg.mean(-1, keepdim=True) + row["eps"])
                recomputed = (
                    original_v
                    + torch.addcmul(bias_grid, torch.from_numpy(gamma), original_v * vn)
                ).numpy()
                assert_metrics((recomputed, target), row["recomputed_unquantized"])
                naive = (
                    original_v
                    + torch.addcmul(
                        torch.from_numpy(beta),
                        torch.from_numpy(gamma),
                        original_v * torch.from_numpy(n),
                    )
                ).numpy()
                assert_metrics((naive, target), row["naive_bias_control"])
                norm64 = np.sqrt(np.square(x.astype(np.float64)).sum((1, 2)))
                bnorm64 = np.sqrt(np.square(spatial(x.astype(np.float64))).sum((1, 2)))
                assert_metrics((bnorm64, norm64), row["real_channel_norm_invariance"])
                real_moved = (
                    spatial(x.astype(np.float64)) * gain
                    + unit.astype(np.float64) * beta
                )
                real_reference = spatial(x.astype(np.float64) * gain + beta)
                assert_metrics(
                    (real_moved, real_reference), row["real_affine_transport"]
                )
                for case in row["cases"]:
                    name = case["case"]
                    source_value = v if name.startswith("basis") else x
                    if name.endswith("bf16"):
                        stored = (
                            torch.from_numpy(source_value).bfloat16().float().numpy()
                        )
                    elif name.startswith("basis-joint"):
                        np.testing.assert_array_equal(
                            data[name + "-joint-errors"], expected_errors
                        )
                        np.testing.assert_array_equal(data[name + "-lower_norm"], lower)
                        np.testing.assert_array_equal(
                            data[name + "-unit_exponent"], units
                        )
                        packets += joint_certificate(data, name, x.shape)
                        stored = binary(v, 8)[0]
                        blocks = tiles(stored).copy()
                        modes = data[name + "-widths"]
                        for t in range(len(blocks)):
                            for r, b in enumerate(modes[t]):
                                if not b:
                                    blocks[t, r] = 0
                                else:
                                    step = 1 << (8 - int(b))
                                    code = np.clip(
                                        np.rint(fine[t, r] / step),
                                        -(1 << (int(b) - 1)),
                                        (1 << (int(b) - 1)) - 1,
                                    )
                                    reconstructed = np.ldexp(
                                        code.astype(np.float32),
                                        exponent[t, r, :, None] + 8 - int(b),
                                    ).reshape(-1)[: x.shape[-1]]
                                    blocks[t, r] = reconstructed
                        stored[0, :hh, :ww] = (
                            blocks.reshape(hh // 4, ww // 4, 4, 4, x.shape[-1])
                            .transpose(0, 2, 1, 3, 4)
                            .reshape(hh, ww, x.shape[-1])
                        )
                    else:
                        stored = binary(source_value, int(name[-1]))[0]
                    t = torch.from_numpy(stored)
                    bias = torch.from_numpy(beta) * (
                        torch.from_numpy(unit) if name.startswith("basis") else 1
                    )
                    changed = (
                        t
                        + torch.addcmul(
                            bias, torch.from_numpy(gamma), t * torch.from_numpy(n)
                        )
                    ).numpy()
                    result = (
                        spatial(changed, inverse=True)
                        if name.startswith("basis")
                        else changed
                    )
                    assert (
                        array_identity(result)
                        == case["metrics"]["reconstructed_output_identity"]
                    )
                    assert_metrics((result, reference), case["metrics"])
                    assert_metrics(
                        (stored, source_value), case["metrics"]["representation_error"]
                    )
                    delta = result.astype(np.float64) - reference.astype(np.float64)
                    np.testing.assert_allclose(
                        np.square(delta).sum(-1),
                        data[name + "-row_error_squared"],
                        rtol=1e-12,
                        atol=1e-14,
                    )
                    np.testing.assert_allclose(
                        np.square(delta).sum((0, 1, 2)),
                        data[name + "-channel_error_squared"],
                        rtol=1e-12,
                        atol=1e-14,
                    )
                    omitted = case["omitted_rows"]
                    if name.startswith("basis-joint"):
                        missing = data[name + "-widths"] == 0
                        assert (
                            omitted
                            == int(missing.sum())
                            == int(
                                np.count_nonzero(
                                    missing & ~np.any(tiles(changed) != 0, -1)
                                )
                            )
                        )
                        count = independent_cost(
                            dict(shape=[*x.shape[1:], 128]), data[name + "-widths"], 4
                        )["packed_source_bytes"]
                    elif name.endswith("bf16"):
                        count = x.size * 2
                    else:
                        b = int(name[-1])
                        h, w, c = x.shape[1:]
                        count = sum(
                            ((h * w * (2 + (min(256, c - s) * b + 7) // 8) + 63) // 64)
                            * 64
                            for s in range(0, c, 256)
                        )
                    assert (
                        count == case["storage_bytes"]
                        and case["preserved_statistic_bytes"] == g.nbytes
                    )
                    assert case["omitted_rows_remain_zero_after_grn"] == omitted
                    rows.append(
                        dict(
                            layer=row["layer"],
                            case=name,
                            storage_bytes=count,
                            squared_error=case["metrics"]["squared_error"],
                            reference_energy=case["metrics"]["reference_energy"],
                            omitted_rows=omitted,
                            dense_receiving_macs=x.shape[1]
                            * x.shape[2]
                            * receiving_shape[0]
                            * receiving_shape[1],
                            elided_receiving_macs=omitted
                            * receiving_shape[0]
                            * receiving_shape[1],
                        )
                    )
                    checked += 1
    return dict(
        checked_local_cases=checked,
        checked_current_source_certificates=packets,
        rows=rows,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "spatial_joint_audit.py",
            "spatial_grn_replay.py",
            "audit_spatial_source_packets.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    torch.set_num_threads(2)
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    result = check(args.capture, args.probe)
    save_report(
        output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            **result,
            parents=[
                dict(report=str(p.resolve().relative_to(ROOT)), sha256=digest(p))
                for p in (args.capture, args.probe)
            ],
            process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            limitations=[
                "Reproduces local primitive outputs/statistics, not a consistent changed network or task result",
                "Native GRN uses the pinned framework; Haar/coding and integer moments are separately recomputed without producer imports",
                "Fresh error planes validate only the pre-GRN fine8 budget, not postnormalization/network accuracy",
                "No producer memory schedule, bank mapping, source latency or target energy measurement",
            ]
        ),
    )
    print(
        result["checked_local_cases"],
        "local cases and",
        result["checked_current_source_certificates"],
        "fresh-source certificates checked",
        flush=True,
    )


if __name__ == "__main__":
    main()
