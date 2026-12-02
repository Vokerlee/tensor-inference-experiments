#!/usr/bin/env python3
"""Independently audit pinned bank-compatible affine sample campaigns."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

from activation_pilot import ROOT, digest, write_json
from affine_packed_numpy_audit import audit_pair, audit_map
from cache_moment_numpy_audit import quantize
from report_headroom_temporal import verify_source


def audit_weights(path, static, archive):
    if digest(path) != static["sha256"]:
        raise ValueError("static evidence changed")
    with np.load(path, allow_pickle=False) as data:
        weights, exponents = data["codes"].copy(), data["exponents"].copy()
        maps = {name: data[name].copy() for name in ("affine-first", "optimal-union")}
    # Torch is used only by safetensors to read and match BF16 source weights.
    raw = (
        archive.get_tensor("decoder." + static["layer"] + ".weight")
        .bfloat16()
        .float()
        .numpy()
    )
    values = raw.transpose(2, 3, 4, 1, 0).reshape(3, -1, len(raw))
    values = np.pad(values, ((0, 0), (0, (-values.shape[1]) % 256), (0, 0))).reshape(
        3, -1, 256, len(raw)
    )
    maximum = np.abs(values).max((0, 2))
    _, power = np.frexp(maximum)
    expected_e = power.astype(np.int32) - 7
    expected_e += maximum > np.ldexp(np.full_like(maximum, 127), expected_e)
    expected_e = np.where(maximum > 0, expected_e, 0).astype(np.int32)
    expected_w = (
        np.rint(np.ldexp(values, -expected_e[None, :, None]))
        .clip(-127, 127)
        .astype(np.int8)
        .reshape(weights.shape)
    )
    np.testing.assert_array_equal(weights, expected_w)
    np.testing.assert_array_equal(exponents, expected_e)
    for name, mapping in maps.items():
        audit_map(
            mapping, weights.shape[2], optimal=name == "optimal-union", weights=weights
        )
    expected_bytes = maps["optimal-union"].size * (
        2 if maps["optimal-union"].shape[1] * 128 <= 65536 else 4
    )
    if static["descriptor_bytes_per_layout"] != expected_bytes:
        raise ValueError("result map descriptor capacity changed")
    return weights, exponents, maps


def generate(campaign, capture_directory, output):
    report = json.loads((campaign / "report.json").read_text())
    capture_path = capture_directory / "report.json"
    capture = json.loads(capture_path.read_text())
    if (
        report["kind"] != "bank-compatible-affine-sample-execution"
        or report["status"] != "complete"
    ):
        raise ValueError("complete declared bank-compatible campaign required")
    verify_source(report, ROOT)
    if (
        digest(capture_path) != report["capture_sha256"]
        or report["checkpoint"] != capture["checkpoint"]
        or capture["status"] != "complete"
        or not capture["capture_matches_native"]
    ):
        raise ValueError("complete unchanged native capture required")
    checkpoint = report["checkpoint"]
    filename = "vae/diffusion_pytorch_model.safetensors"
    path = (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + checkpoint["repository"].replace("/", "--"))
        / "snapshots"
        / checkpoint["revision"]
        / filename
    )
    if digest(path) != checkpoint["files_sha256"][filename]:
        raise ValueError("checkpoint changed")
    layer_lookup = {entry["layer"]: entry for entry in report["layers"]}
    if len(layer_lookup) != len(report["layers"]):
        raise ValueError("duplicate prepared layer")
    selected = sorted({call["layer"] for call in capture["calls"] if "arrays" in call})
    limit = report["settings"]["max_layers"]
    if limit:
        selected = selected[:limit]
    expected_calls = {
        index
        for index, call in enumerate(capture["calls"])
        if "arrays" in call and call["layer"] in selected
    }
    if (
        set(layer_lookup) != set(selected)
        or len(report["evidence"]) != len(expected_calls)
        or {item["call"] for item in report["evidence"]} != expected_calls
    ):
        raise ValueError("incomplete or duplicated captured layer/call coverage")
    checked, seen = 0, set()
    with safe_open(path, framework="pt", device="cpu") as archive:
        for layer in selected:
            static = layer_lookup[layer]
            weights, exponents, maps = audit_weights(
                campaign / static["file"], static, archive
            )
            for entry in report["evidence"]:
                if entry["layer"] != layer:
                    continue
                index = entry["call"]
                call = capture["calls"][index]
                if call["layer"] != layer:
                    raise ValueError("native receiving layer changed")
                if digest(campaign / entry["file"]) != entry["sha256"]:
                    raise ValueError("output evidence changed")
                source_path = capture_directory / call["arrays"]
                if (
                    digest(source_path) != entry["source_sha256"]
                    or entry["source_sha256"] != call["arrays_sha256"]
                ):
                    raise ValueError("native source changed")
                with np.load(source_path, allow_pickle=False) as sample:
                    source = sample["source"].copy()
                channels = call["input_shape"][1]
                source = (
                    source.reshape(*source.shape[:-1], channels, 3, 3)
                    .transpose(0, 1, 2, 4, 5, 3)
                    .reshape(*source.shape[:-1], 9 * channels)
                )
                with np.load(campaign / entry["file"], allow_pickle=False) as arrays:
                    for pair, values in enumerate(source):
                        padded = np.pad(
                            values, ((0, 0), (0, 0), (0, (-values.shape[-1]) % 256))
                        )
                        codes, exponent = quantize(
                            padded.reshape(4, padded.shape[1], -1, 256), 8
                        )
                        codes = codes.astype(np.int8).reshape(padded.shape)
                        prefix = f"pair{pair}-"
                        np.testing.assert_array_equal(codes, arrays[prefix + "codes"])
                        np.testing.assert_array_equal(
                            exponent, arrays[prefix + "exponents"]
                        )
                        rows = [
                            row
                            for row in report["rows"]
                            if row["call"] == index and row["pair"] == pair
                        ]
                        checked += audit_pair(
                            codes,
                            exponent,
                            weights,
                            exponents,
                            maps,
                            rows,
                            arrays,
                            prefix,
                        )
                        seen.update((index, pair, row["layout"]) for row in rows)
                print(
                    index,
                    layer,
                    "independent NumPy products and work match",
                    flush=True,
                )
    if checked != len(report["rows"]) or len(seen) != len(report["rows"]):
        raise ValueError("duplicate or unmatched policy records")
    output.mkdir(parents=True, exist_ok=False)
    summary = {
        "schema": 1,
        "status": "pass",
        "checked_policy_records": checked,
        "auditor_sha256": {
            name: digest(ROOT / "scripts" / name)
            for name in (
                "report_affine_packed_samples.py",
                "affine_packed_numpy_audit.py",
                "affine_temporal_numpy_audit.py",
                "cache_moment_numpy_audit.py",
            )
        },
        "limitations": [
            "Complete FP32 outputs, A8/W8 codes/scales, static map optimum and operation counters independently rebuilt",
            "Isolated native samples, not a changed full-network trajectory or hardware energy result",
            "The conditional output-bank interface is not established by numerical identity",
        ],
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.campaign, args.capture, args.output)


if __name__ == "__main__":
    main()
