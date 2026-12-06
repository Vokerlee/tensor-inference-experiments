"""Independent NumPy task, immutable source and count audit; no model replay."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_campaign(directory):
    root = Path.cwd()
    report = json.loads((directory / "report.json").read_text())
    assert report["status"] == "complete" and report["native_repeat_identical"]
    assert not report["experiments"]["dirty"]
    for name, sha in report["source_sha256"].items():
        blob = subprocess.check_output(
            ["git", "show", report["experiments"]["commit"] + ":scripts/" + name]
        )
        assert hashlib.sha256(blob).hexdigest() == sha, name
    path = root / report["arrays"]
    assert digest(path) == report["arrays_sha256"]
    with np.load(path, allow_pickle=False) as saved:
        arrays = {key: saved[key].copy() for key in saved.files}
    gallery_path = root / report["gallery"]["path"] / "gallery.npz"
    assert digest(gallery_path) == report["gallery"]["gallery_sha256"]
    with np.load(gallery_path, allow_pickle=False) as saved:
        gallery, gallery_labels = saved["features"].astype(np.float64), saved["labels"]
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
    count = report["dataset"]["actual_queries"]
    assert len(report["input_identities"]) == count
    assert (
        arrays["labels"].tolist() == report["dataset"]["allocation"]["targets"][:count]
    )
    native = arrays["native__features"].astype(np.float64)
    native_predictions = arrays["native__predictions"]
    geometry = report["geometry"]
    assert geometry["matrix_and_conv_macs"] == sum(
        geometry[key]
        for key in (
            "conv_macs",
            "linear_macs",
            "attention_macs",
            "other_explicit_matrix_macs",
        )
    )
    assert geometry["attention_calls"] == 12 and geometry["linear_macs"] == 5541986304
    assert geometry["matrix_and_conv_macs"] == 6245286912
    assert np.isclose(
        geometry["selected_fraction"], 5541986304 / 6245286912, atol=1e-15, rtol=0
    )
    capacity = []
    for name, row in report["settings"]["weight_bank"].items():
        outputs, reduction = row["original"]["shape"]
        groups = (reduction + 255) // 256
        assert row["codes"]["shape"] == [outputs, groups, 256]
        assert row["steps"]["shape"] == [outputs, groups]
        padded_outputs = (outputs + 127) // 128 * 128
        capacity.append(
            dict(
                layer=name,
                rows=261,
                reduction=reduction,
                outputs=outputs,
                hypothetical_bf16_lhs_rhs_argument_payload_bytes=2
                * (261 + outputs)
                * reduction,
                hypothetical_padded_i8_lhs_rhs_argument_payload_bytes=(
                    261 + padded_outputs
                )
                * groups
                * 256,
                fp32_whole_layer_output_payload_bytes=4 * 261 * outputs,
                prepared_weight_scale_bytes=4 * padded_outputs * groups,
                proposed_source_exponent_bytes=2 * 261 * groups,
            )
        )
    cases = []
    for case in report["cases"]:
        name = case["name"]
        raw = arrays[name + "__features"]
        identity = case["output_identity"]
        assert identity == dict(
            dtype=raw.dtype.str,
            shape=list(raw.shape),
            sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
        )
        actual = raw.astype(np.float64)
        assert raw.shape == (count, 384) and np.isfinite(raw).all()
        norms = np.linalg.norm(actual, axis=1, keepdims=True)
        similarities = (actual / norms) @ gallery.T
        neighbors = np.argsort(-similarities, axis=1, kind="stable")[:, :5]
        predictions = []
        for row in gallery_labels[neighbors]:
            votes = np.bincount(row, minlength=100)
            predictions.append(
                next(int(label) for label in row if votes[label] == votes.max())
            )
        np.testing.assert_array_equal(predictions, arrays[name + "__predictions"])
        np.testing.assert_array_equal(neighbors, arrays[name + "__neighbors"])
        np.testing.assert_allclose(
            np.take_along_axis(similarities, neighbors, axis=1),
            arrays[name + "__similarities"],
            rtol=1e-12,
            atol=1e-12,
        )
        errors = np.linalg.norm(actual - native, axis=1) / np.linalg.norm(
            native, axis=1
        )
        cosine = np.sum(actual * native, axis=1) / (
            norms[:, 0] * np.linalg.norm(native, axis=1)
        )
        metrics = dict(
            queries=count,
            correct=int(np.sum(predictions == arrays["labels"])),
            native_prediction_agreement=int(np.sum(predictions == native_predictions)),
            mean_relative_feature_l2=float(errors.mean()),
            maximum_relative_feature_l2=float(errors.max()),
            mean_feature_cosine=float(cosine.mean()),
        )
        for key, value in metrics.items():
            assert np.isclose(value, case["metrics"][key], rtol=1e-12, atol=1e-12), (
                name,
                key,
            )
        np.testing.assert_allclose(
            errors, arrays[name + "__relative_feature_l2"], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            cosine, arrays[name + "__feature_cosine"], rtol=1e-12, atol=1e-12
        )
        if name in ("native", "weights8"):
            assert not case["layers"] and not case["integer_partial_layers"]
            continue
        assert len(case["layers"]) == len(case["integer_partial_layers"]) == 48
        assert set(case["layers"]) == set(report["settings"]["selected_layers"])
        assert (
            sum(row["mathematical_macs"] for row in case["layers"].values())
            == geometry["linear_macs"] * count
        )
        for layer, row in case["layers"].items():
            N, K = report["settings"]["weight_bank"][layer]["original"]["shape"]
            G = (K + 255) // 256
            rows = row["source_values"] // K
            assert row["source_values"] == rows * K and rows == 261 * count
            assert row["calls"] == count and row["source_groups"] == rows * G
            partial = case["integer_partial_layers"][layer]
            padded_N = (N + 127) // 128 * 128
            vectors = rows * G * padded_N // 128
            assert partial["integer_product_calls"] == count * G
            assert partial["source_rows"] == rows * G
            assert partial["valid_integer_values"] == rows * G * N
            assert partial["padded_integer_values"] == vectors * 128
            assert partial["fixed_fp32_interface_capacity_bytes"] == vectors * 512
            assert partial["hypothetical_source_shift_bytes"] == rows * G
            assert (
                sum(partial["nonzero_source_common_power2_histogram"])
                + partial["zero_source_rows"]
                == rows * G
            )
            for kind in ("raw", "normalized"):
                h = partial[kind + "_frame_signed_width_histogram"]
                assert len(h) == 33 and sum(h) == vectors
                assert partial[kind + "_frame_vectors"] == vectors
                narrow = sum(h[:17])
                medium = sum(h[:25])
                assert partial[kind + "_int16_frame_vectors"] == narrow
                assert partial[kind + "_int24_frame_vectors"] == medium == vectors
                payload = (
                    narrow * 256 + (medium - narrow) * 384 + (vectors - medium) * 512
                )
                assert partial[kind + "_hypothetical_frame_payload_bytes"] == payload
                assert partial[kind + "_hypothetical_mode_bytes"] == vectors
                assert (
                    partial[kind + "_hypothetical_64byte_aligned_with_mode_bytes"]
                    == payload + vectors * 64
                )
                assert partial[kind + "_zero_frame_vectors"] <= narrow
        for key, value in case["totals"].items():
            assert value == sum(row.get(key, 0) for row in case["layers"].values()), (
                name,
                key,
            )
        partials = case["integer_partial_layers"]
        total = {
            key: sum(row.get(key, 0) for row in partials.values())
            for key in next(iter(partials.values()))
            if not isinstance(next(iter(partials.values()))[key], list)
        }
        cases.append(
            dict(
                name=name, metrics=metrics, totals=case["totals"], partial_totals=total
            )
        )
    return report, arrays, cases, capacity


def main():
    paths = [Path(p) for p in sys.argv[1:]]
    collected = [check_campaign(path) for path in paths]
    if len(collected) == 2:
        first, second = collected
        n = first[0]["dataset"]["actual_queries"]
        for key in ("checkpoint", "settings", "geometry", "gallery"):
            assert first[0][key] == second[0][key], key
        assert first[0]["input_identities"] == second[0]["input_identities"][:n]
        for key, values in first[1].items():
            if key.endswith("__similarities"):
                np.testing.assert_allclose(
                    values, second[1][key][:n], rtol=1e-12, atol=1e-12
                )
            else:
                np.testing.assert_array_equal(values, second[1][key][:n])
    print(
        json.dumps(
            dict(
                status="pass",
                auditor_sha256=digest(Path(__file__)),
                scope="independent NumPy task/vote metrics, gallery hash, committed source blobs, geometry and per-layer count arithmetic; no hidden activation or weight-bank reconstruction",
                prefix_comparison="FP32 descriptors/predictions/neighbors and per-query errors exact; FP64 evaluator cosine similarities within1e-12 across evaluator batch sizes",
                campaigns=[str(p) for p in paths],
                cases=[row[2] for row in collected],
                layer_capacity_payloads=[row[3] for row in collected],
                capacity_limits="payload-only hypothetical BF16/I8 argument residency, distinct from CPU FP32 arithmetic; target shares2MiB between both operands and has2MiB result SRAM; descriptors, tags, buffers, double buffering, weight/context programming and register residency remain separate",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
