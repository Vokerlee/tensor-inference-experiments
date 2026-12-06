"""Independent affine8 output replay, without the new encoder or executor."""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from audit_opportunistic_precision import metrics
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from producer_affine_quant import encode as old_affine_encode
from one_sided_post_precision import encode_limit
from winograd_error_observer import restore_products, subtile_inputs
from winograd_reference import transform_weights, transforms


ROOT = Path(__file__).resolve().parents[1]


def zero_point_rows(values):
    codes = np.empty(values.shape, np.int8)
    steps = np.empty(values.shape[:-1], np.float32)
    centers = np.empty(values.shape[:-1], np.int16)
    clipped = np.empty(values.shape[:-1], np.uint16)
    for index in np.ndindex(values.shape[:-1]):
        row = values[index]
        lower = min(0.0, float(row.min()))
        upper = max(0.0, float(row.max()))
        ideal = (upper - lower) / 255 if upper != lower else 1.0
        step = np.float32(ideal)
        if float(step) < ideal:
            step = np.nextafter(step, np.float32(np.inf))
        assert np.isfinite(step) and step >= np.finfo(np.float32).tiny
        z = int(np.clip(np.rint(np.float32(-lower) / step), 0, 255))
        if lower == upper:
            z = 128
        raw = np.rint(row / step) + z
        codes[index] = (np.clip(raw, 0, 255).astype(np.int16) - 128).astype(np.int8)
        steps[index], centers[index] = step, 128 - z
        clipped[index] = int(np.sum((raw < 0) | (raw > 255)))
    return codes, steps, centers, clipped


def replay(data, weight, bias, record, old_parent, arrays):
    source = subtile_inputs(torch.from_numpy(data["patches"]), 2).numpy()
    transformed_w = transform_weights(
        torch.from_numpy(weight), transforms(2, dtype=torch.float32)
    ).numpy()
    old_weights = next(
        c for c in old_parent["cases"] if c["key"] == "exact-producer-trim"
    )
    checked = []
    for case in record["cases"]:
        mode = case["name"]
        if mode not in ("free-offset8", "zero-point8"):
            continue
        accumulated = None
        dot_values = 0
        source_values = 0
        for g, group in enumerate(case["groups"]):
            values = source[:, :, g * 256 : (g + 1) * 256]
            shape = values.shape[:-1]
            if mode == "free-offset8":
                packed = old_affine_encode(
                    values.reshape(-1, values.shape[-1]),
                    bits=8,
                    cell=256,
                    reduction=256,
                    binary=False,
                )
                q = packed.codes().reshape(values.shape)
                step, parameter = packed.steps().reshape(shape), packed.offsets.reshape(
                    shape
                )
                reconstructed = (
                    q.astype(np.float64) * step[..., None] + parameter[..., None]
                )
                assert array_identity(parameter) == group["source_offsets"]
                np.testing.assert_array_equal(arrays[f"{mode}_g{g}_offsets"], parameter)
                clips = 0
            else:
                q, step, parameter, clipped = zero_point_rows(values)
                reconstructed = (q.astype(np.float64) + parameter[..., None]) * step[
                    ..., None
                ]
                assert array_identity(parameter) == group["source_centers"]
                np.testing.assert_array_equal(arrays[f"{mode}_g{g}_centers"], parameter)
                np.testing.assert_array_equal(
                    arrays[f"{mode}_g{g}_clipped_values"], clipped
                )
                clips = int(clipped.sum())
            assert array_identity(q) == group["source_codes"]
            assert array_identity(step) == group["source_steps"]
            np.testing.assert_array_equal(arrays[f"{mode}_g{g}_steps"], step)
            np.testing.assert_array_equal(
                arrays[f"g{g}_source_minimum"], values.min(-1)
            )
            np.testing.assert_array_equal(
                arrays[f"g{g}_source_maximum"], values.max(-1)
            )
            np.testing.assert_array_equal(
                arrays[f"g{g}_source_squared_energy"],
                np.sum(values.astype(np.float64) ** 2, axis=-1),
            )
            error = np.sum((reconstructed - values.astype(np.float64)) ** 2, axis=-1)
            np.testing.assert_array_equal(
                arrays[f"{mode}_g{g}_ideal_affine_coefficient_error_squared"], error
            )
            assert group["ideal_affine_coefficient_error_squared"] == float(error.sum())
            assert (
                group["clipped_source_values"] == clips
                and group["source_row_count"] == step.size
            )
            assert group["constant_source_rows"] == int(
                np.sum(values.min(-1) == values.max(-1))
            )
            e = encode_limit(
                transformed_w[:, g * 256 : (g + 1) * 256].transpose(0, 2, 1), 127
            )
            rhs = e.codes.transpose(0, 2, 1)
            historic = old_weights["groups"][g]
            assert array_identity(rhs) == historic["weight_codes"]
            assert array_identity(e.steps) == historic["weight_steps"]
            sums = rhs.astype(np.int64).sum(axis=1).astype(np.int16)
            assert array_identity(sums) == group["prepared_weight_sums"]
            dot = (q.astype(np.float64) @ rhs.astype(np.float64)).astype(np.int32)
            assert array_identity(dot) == group["integer_output_identity"]
            if mode == "free-offset8":
                part = np.multiply(
                    dot.astype(np.float32), step[..., None], dtype=np.float32
                )
                adjustment = np.multiply(
                    sums[:, None].astype(np.float32),
                    parameter[..., None],
                    dtype=np.float32,
                )
                part = np.add(part, adjustment, dtype=np.float32)
            else:
                widened = q.astype(np.int32) + parameter[..., None].astype(np.int32)
                exact = (widened.astype(np.float64) @ rhs.astype(np.float64)).astype(
                    np.int32
                )
                assert array_identity(exact) == group["merged_integer_output_identity"]
                part = np.multiply(
                    exact.astype(np.float32), step[..., None], dtype=np.float32
                )
            assert array_identity(part) == group["fp32_source_retirement_identity"]
            part = np.multiply(part, e.steps[:, None, :], dtype=np.float32)
            accumulated = (
                part
                if accumulated is None
                else np.add(accumulated, part, dtype=np.float32)
            )
            low_rows = int(np.any(q != 0, axis=-1).sum())
            panels = (rhs.shape[-1] + 127) // 128
            corrections = contexts = 0
            for plane in range(rhs.shape[0]):
                for first in range(0, rhs.shape[-1], 128):
                    assert np.any(rhs[plane, :, first : first + 128])
                    if np.any(sums[plane, first : first + 128]):
                        n = int(np.count_nonzero(parameter[plane]))
                        corrections += n
                        contexts += bool(n)
            expected = dict(
                matrix_vectors=low_rows * panels,
                correction_vectors=corrections,
                padded_correction_components=128 * corrections,
                source_header_bytes=step.size * (8 if mode == "free-offset8" else 6),
                compact_source_header_logical_bytes=step.size
                * (8 if mode == "free-offset8" else 5),
                prepared_weight_sum_logical_bytes=sums.size * 2,
                prepared_weight_sum_padded_bytes=rhs.shape[0] * panels * 256,
                uncached_weight_sum_read_bytes=256 * corrections,
                once_per_context_weight_sum_read_bytes=contexts * 256,
            )
            for key, value in expected.items():
                assert group[key] == value, key
            dot_values += dot.size
            source_values += q.size
        output = restore_products(torch.from_numpy(accumulated), 2).numpy()
        if bias is not None:
            output += bias[None, :, None, None]
        assert array_identity(output) == case["output_identity"]
        actual, region = metrics(output, data["reference_fp64"])
        assert actual == case["metrics"]
        np.testing.assert_array_equal(arrays[mode + "_region_error_squared"], region)
        checked.append(
            dict(
                name=mode,
                source_values_checked=source_values,
                integer_values_checked=dot_values,
                final_values_checked=output.size,
                passed=True,
            )
        )
    assert len(checked) == 2
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "producer_affine_quant.py",
            "one_sided_post_precision.py",
            "audit_opportunistic_precision.py",
            "frozen_spatial_inputs.py",
            "winograd_error_observer.py",
            "winograd_reference.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete" and len(source["operators"]) == 48
    adaptive_path = ROOT / source["adaptive_report"]
    assert digest(adaptive_path) == source["adaptive_report_sha256"]
    adaptive = json.loads(adaptive_path.read_text())
    parent_path = ROOT / adaptive["source_report"]
    assert digest(parent_path) == adaptive["source_report_sha256"]
    parent = json.loads(parent_path.read_text())
    precision_path = ROOT / parent["precision_report"]
    assert digest(precision_path) == parent["precision_report_sha256"]
    precision = json.loads(precision_path.read_text())
    work_path = ROOT / precision["source_report"]
    assert digest(work_path) == precision["source_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        operators=[],
        limitations=[
            "Reuses the established free-offset producer encoder and frozen loader/F2/W8/inverse conventions; no new affine encoder or executor imported.",
            "Reconstructs zero points row by row and products via binary64; verifies frozen arithmetic and conditional ledgers, not device energy or whole-network quality.",
        ],
    )
    for i, (identity, data, weight, bias) in enumerate(operators(ROOT, work_path)):
        record = source["operators"][i]
        assert all(record[key] == value for key, value in identity.items())
        assert (
            identity["capture"],
            identity["layer"],
            identity["source_arrays_sha256"],
        ) == (record["capture"], record["layer"], record["source_arrays_sha256"])
        for case in record["cases"][:3]:
            golden = next(
                c
                for c in adaptive["operators"][i]["cases"]
                if c["name"] == case["name"]
            )
            assert (
                all(
                    case[k] == golden[k]
                    for k in ("metrics", "groups", "output_identity")
                )
                and case["historical_match"]
            )
        path = ROOT / record["arrays"]
        assert digest(path) == record["arrays_sha256"]
        with np.load(path, allow_pickle=False) as arrays:
            old_arrays = ROOT / adaptive["operators"][i]["arrays"]
            assert digest(old_arrays) == adaptive["operators"][i]["arrays_sha256"]
            with np.load(old_arrays, allow_pickle=False) as historic:
                for case in record["cases"][:3]:
                    key = case["name"] + "_region_error_squared"
                    np.testing.assert_array_equal(arrays[key], historic[key])
            checks = replay(data, weight, bias, record, parent["operators"][i], arrays)
        report["operators"].append(
            dict(
                capture=identity["capture"],
                layer=identity["layer"],
                cases=checks,
                passed=True,
            )
        )
        if (i + 1) % 12 == 0:
            save_report(output / "report.json", report)
        print(json.dumps(dict(operator=i, passed=True)), flush=True)
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - start,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
