"""Independently rebuild gain-placement operands and replay every integer output.

No producer placement/weight preparation or receiving oracle is imported.
NumPy FP64 dots on integer operands are exact for K256, then explicit FP32
scale operations reproduce the declared arithmetic. The pinned framework
defines native GRN, dense floating references and the fixed beta projection.
This is a local arithmetic audit, not a network-quality or hardware estimate.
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
from spatial_grn_replay import binary, spatial


ROOT = Path(__file__).resolve().parents[1]


def prepare(values):
    n, c = values.shape
    grouped = np.pad(values, ((0, 0), (0, (-c) % 256))).reshape(n, -1, 256)
    maxima = np.max(np.abs(grouped), -1)
    exact = np.where(maxima > 0, maxima.astype(np.float64) / 127, 1)
    steps = exact.astype(np.float32)
    steps = np.where(
        steps.astype(np.float64) < exact, np.nextafter(steps, np.float32(np.inf)), steps
    )
    assert np.isfinite(steps).all() and (steps >= np.finfo(np.float32).tiny).all()
    codes = np.rint(grouped / steps[..., None]).astype(np.int8)
    assert np.abs(codes.astype(np.int16)).max() <= 127
    values = (codes.astype(np.float32) * steps[..., None]).reshape(n, -1)[:, :c]
    return codes, steps, values.copy()


def source(x, name, modes):
    transformed = name.startswith("basis")
    values = spatial(x) if transformed else x
    bits = 8 if transformed else int(name[-1])
    _, codes, exponents = binary(values, bits)
    h, w, c = x.shape[1:]
    widths = np.full((h, w), bits, np.uint8)
    if "joint" in name:
        tile = 0
        for y in range(0, h - 3, 4):
            for z in range(0, w - 3, 4):
                widths[y : y + 4, z : z + 4] = modes[tile].reshape(4, 4)
                tile += 1
        assert tile == len(modes) and np.all(modes[:, 0] == 8)
        for row, width in enumerate(widths.ravel()):
            if width == 0:
                codes[row] = 0
                exponents[row] = 0
            elif width < 8:
                shift = 8 - int(width)
                limit = 1 << (int(width) - 1)
                codes[row] = np.clip(
                    np.rint(codes[row].astype(np.float64) / (1 << shift)),
                    -limit,
                    limit - 1,
                ).astype(np.int8)
                exponents[row] += shift
    values = (
        np.ldexp(codes.astype(np.float32), exponents[..., None])
        .reshape(h * w, -1)[:, :c]
        .reshape(x.shape)
    )
    return values, codes, exponents, widths.ravel() > 0, transformed


def integer_product(codes, exponents, weight_codes, weight_steps):
    rows, groups, _ = codes.shape
    result = np.zeros((rows, len(weight_codes)), np.float32)
    for group in range(groups):
        # Every product and partial sum is an integer of magnitude <2**23.
        # FP64 exactly represents all intermediate additions in this dot.
        dot = (
            codes[:, group].astype(np.float64)
            @ weight_codes[:, group].astype(np.float64).T
        )
        assert (
            np.all(dot == np.rint(dot))
            and np.abs(dot).max(initial=0) <= 256 * 128 * 128
        )
        weighted = dot.astype(np.float32) * weight_steps[:, group]
        result += np.ldexp(weighted, exponents[:, group, None])
    return result


def check_metrics(actual, reference, recorded):
    delta = actual.astype(np.float64) - reference.astype(np.float64)
    square, energy = float(np.square(delta).sum()), float(
        np.square(reference.astype(np.float64)).sum()
    )
    for key, value in (
        ("squared_error", square),
        ("reference_energy", energy),
        ("relative_l2", np.sqrt(square / energy)),
        ("maximum_absolute_error", np.abs(delta).max()),
    ):
        assert np.isclose(value, recorded[key], rtol=2e-10, atol=1e-13), key
    return delta


@torch.inference_mode()
def check(capture_path, transport_path, candidate_path):
    capture, transport, candidate = (
        json.loads(p.read_text())
        for p in (capture_path, transport_path, candidate_path)
    )
    assert all(
        r["status"] == "complete" and not r["experiments"]["dirty"]
        for r in (capture, transport, candidate)
    )
    assert (
        len(capture["calls"]) == len(transport["calls"]) == len(candidate["calls"]) > 0
    )
    assert candidate["parents"] == [
        dict(report=str(p.resolve().relative_to(ROOT)), sha256=digest(p))
        for p in (capture_path, transport_path)
    ]
    checkpoint = local_checkpoint(
        capture["checkpoint"]["repository"], capture["checkpoint"]["revision"]
    )
    assert (
        digest(checkpoint / "model.safetensors")
        == capture["checkpoint"]["files_sha256"]["model.safetensors"]
    )
    checked = []
    with safe_open(checkpoint / "model.safetensors", framework="np") as weights:
        for native, previous, row in zip(
            capture["calls"], transport["calls"], candidate["calls"], strict=True
        ):
            assert native["layer"] == previous["layer"] == row["layer"]
            paths = [ROOT / r["arrays"] for r in (native, previous, row)]
            assert all(
                digest(p) == r["arrays_sha256"]
                for p, r in zip(paths, (native, previous, row), strict=True)
            )
            with np.load(paths[0], allow_pickle=False) as data, np.load(
                paths[1], allow_pickle=False
            ) as modes, np.load(paths[2], allow_pickle=False) as saved:
                x, gamma, beta, normalized = (
                    data[k] for k in ("source", "gamma", "beta", "original_n")
                )
                layer = GlobalResponseNorm(x.shape[-1], eps=native["eps"])
                layer.weight.copy_(torch.from_numpy(gamma))
                layer.bias.copy_(torch.from_numpy(beta))
                native_norm = layer(torch.from_numpy(x))
                assert (
                    array_identity(native_norm.numpy())
                    == native["native_output_identity"]
                )
                receiver = row["layer"].replace(".grn", ".fc2")
                w, bias = weights.get_tensor(receiver + ".weight"), weights.get_tensor(
                    receiver + ".bias"
                )
                assert row["shape"] == list(x.shape) and row["receiver_outputs"] == len(
                    bias
                )
                expected_cases = {
                    (name, placement)
                    for name in (
                        "raw5",
                        "raw6",
                        "raw8",
                        "basis8",
                        "basis-joint-t4",
                        "basis-joint-t6",
                    )
                    for placement in ("activation", "weight")
                }
                assert len(row["cases"]) == len(expected_cases)
                assert {
                    (case["case"], case["placement"]) for case in row["cases"]
                } == expected_cases
                q, s, decoded = prepare(w)
                gain = (1 + gamma * normalized).reshape(-1)
                dq, ds, dynamic = prepare(decoded * gain)
                offset = functional.linear(
                    torch.from_numpy(beta),
                    torch.from_numpy(decoded),
                    torch.from_numpy(bias),
                ).numpy()
                for key, value in (
                    ("fixed_codes", q),
                    ("fixed_steps", s),
                    ("dynamic_codes", dq),
                    ("dynamic_steps", ds),
                    ("gain", gain),
                    ("offset", offset),
                ):
                    np.testing.assert_array_equal(
                        saved[key].view(np.uint8), value.view(np.uint8)
                    )
                reference = functional.linear(
                    native_norm, torch.from_numpy(decoded), torch.from_numpy(bias)
                ).numpy()
                native_reference = functional.linear(
                    native_norm, torch.from_numpy(w), torch.from_numpy(bias)
                ).numpy()
                assert array_identity(reference) == row["fixed_reference_identity"]
                assert (
                    array_identity(native_reference) == row["native_reference_identity"]
                )
                check_metrics(reference, native_reference, row["fixed_weight_only"])
                collapsed = (
                    functional.linear(
                        torch.from_numpy(x * gain), torch.from_numpy(decoded)
                    ).numpy()
                    + offset
                )
                check_metrics(
                    collapsed, reference, row["collapsed_real_affine_control"]
                )
                check_metrics(dynamic, decoded * gain, row["dynamic_weight_error"])
                for case in row["cases"]:
                    name, placement = case["case"], case["placement"]
                    values, codes, exp, active, transformed = source(
                        x, name, modes[name + "-widths"] if "joint" in name else None
                    )
                    if placement == "activation":
                        _, aq, ae = binary(
                            values.reshape(-1, x.shape[-1])[active] * gain, 8
                        )
                        codes, exp = np.zeros_like(codes), np.zeros_like(exp)
                        codes[active], exp[active] = aq, ae
                    else:
                        assert placement == "weight"
                    assert array_identity(codes) == case["code_identity"]
                    assert array_identity(exp) == case["exponent_identity"]
                    wq, ws = (q, s) if placement == "activation" else (dq, ds)
                    result = np.zeros((len(active), len(bias)), np.float32)
                    result[active] = integer_product(codes[active], exp[active], wq, ws)
                    result = result.reshape(*x.shape[:-1], len(bias))
                    if transformed:
                        result = spatial(result, inverse=True)
                    result += offset
                    assert array_identity(result) == case["output_identity"]
                    delta = check_metrics(
                        result, reference, case["versus_fixed_weight"]
                    )
                    check_metrics(
                        result, native_reference, case["versus_native_weight"]
                    )
                    key = name + "-" + placement
                    np.testing.assert_array_equal(
                        np.square(delta).sum(-1), saved[key + "-row_squared_error"]
                    )
                    np.testing.assert_array_equal(
                        np.square(delta).sum((0, 1, 2)),
                        saved[key + "-channel_squared_error"],
                    )
                    old = next(r for r in previous["cases"] if r["case"] == name)
                    assert case["stored_source_bytes"] == old["storage_bytes"]
                    assert case["retained_rows"] == int(active.sum())
                    assert case["receiving_math_macs"] == int(active.sum()) * x.shape[
                        -1
                    ] * len(bias)
                    assert case["current_gain_scalar_multiplications"] == (
                        int(active.sum()) * x.shape[-1]
                        if placement == "activation"
                        else w.size
                    )
                    assert case["current_activation_quantized_values"] == (
                        int(active.sum()) * x.shape[-1]
                        if placement == "activation"
                        else 0
                    )
                    assert case["current_weight_quantized_values"] == (
                        w.size if placement == "weight" else 0
                    )
                h, width, c = x.shape[1:]
                n = len(bias)
                assert row["m_over_n"] == h * width / n
                assert row["logical_fixed_weight_read_bytes"] == q.nbytes + s.nbytes
                assert (
                    row["prepared_integer_weight_bytes"]
                    == ((n + 127) // 128 * 128) * ((c + 255) // 256) * 260
                )
                checked.append(
                    dict(
                        layer=row["layer"],
                        cases=len(row["cases"]),
                        all_integer_outputs_byte_identical=True,
                        all_row_channel_errors_identical=True,
                        source_modes_unchanged=True,
                    )
                )
                print(row["layer"], "audited", flush=True)
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "transport", "candidate", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "spatial_grn_replay.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    checked = check(args.capture, args.transport, args.candidate)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            parents=[
                dict(report=str(p.resolve().relative_to(ROOT)), sha256=digest(p))
                for p in (args.capture, args.transport, args.candidate)
            ],
            checked=checked,
            cases=sum(r["cases"] for r in checked),
            maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        ),
    )
    print(
        sum(r["cases"] for r in checked),
        "integer receiving outputs independently verified",
        flush=True,
    )


if __name__ == "__main__":
    main()
