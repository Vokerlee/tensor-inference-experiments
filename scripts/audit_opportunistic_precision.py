"""Independent coverage packets and A8/A9 policy reconstruction.

Shares immutable parent input/FP32-F2/quantizer/W8/inverse conventions. Imports
none of the new coverage encoder, selection rule or sparse dot executor.
"""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from audit_activation_high_correction import route_ledger
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from one_sided_post_precision import encode_limit
from winograd_error_observer import restore_products, subtile_inputs
from winograd_precision_control import encode
from winograd_reference import transform_weights, transforms


ROOT = Path(__file__).resolve().parents[1]


def check_packets(high, data, prefix):
    flat = high.reshape(-1, high.shape[-1])
    degree = np.sum(high != 0, axis=-1)
    expected = np.where((degree.ravel() > 0) & (degree.ravel() <= 8))[0]
    rows = data[prefix + "sparse_rows"]
    offsets = data[prefix + "sparse_offsets"]
    indices = data[prefix + "sparse_indices"]
    values = data[prefix + "sparse_values"]
    assert (
        rows.dtype == offsets.dtype == np.uint32
        and indices.dtype == np.uint8
        and values.dtype == np.int8
    )
    np.testing.assert_array_equal(rows, expected)
    assert (
        len(offsets) == len(rows) + 1
        and offsets[0] == 0
        and offsets[-1] == len(indices) == len(values)
    )
    for i, row in enumerate(rows):
        positions = np.where(flat[row] != 0)[0]
        first, last = int(offsets[i]), int(offsets[i + 1])
        assert last - first == len(positions)
        np.testing.assert_array_equal(indices[first:last], positions)
        np.testing.assert_array_equal(values[first:last], flat[row, positions])
    np.testing.assert_array_equal(data[prefix + "high_degree"], degree)
    np.testing.assert_array_equal(data[prefix + "high_maximum"], np.abs(high).max(-1))
    return degree


def check_coverage_group(source, encoding, group, data, prefix, radix, panels):
    q = encoding.codes
    high = (q + radix // 2) // radix
    low = q - radix * high
    assert (
        array_identity(q) == group["source_codes"]
        and array_identity(encoding.steps) == group["source_steps"]
    )
    assert (
        array_identity(low.astype(np.int8)) == group["low_codes"]
        and array_identity(high.astype(np.int8)) == group["high_codes"]
    )
    degree = check_packets(high, data, prefix)
    np.testing.assert_array_equal(
        data[prefix + "low_present"], np.any(low != 0, axis=-1)
    )
    energy = np.sum(source.astype(np.float64) ** 2, axis=-1)
    error = np.sum(
        (q.astype(np.float64) * encoding.steps[:, :, None] - source) ** 2, axis=-1
    )
    np.testing.assert_array_equal(data[prefix + "coefficient_energy"], energy)
    np.testing.assert_array_equal(data[prefix + "coefficient_error_squared"], error)
    assert group["coefficient_energy"] == float(energy.sum()) and group[
        "coefficient_error_squared"
    ] == float(error.sum())
    low_count = int(np.any(low != 0, axis=-1).sum()) * panels
    high_count = int((degree > 0).sum()) * panels
    assert group["low_vectors"] == low_count and group["high_vectors"] == high_count
    assert group["dense_part_vectors"] == low_count + high_count
    assert (
        group["high_degree_histogram"]
        == (np.bincount(degree.ravel(), minlength=257) * panels).tolist()
    )
    flat = high.reshape(-1, high.shape[-1])
    for route in group["routes"]:
        threshold = route["threshold"]
        assert threshold in (1, 2, 4, 8)
        selected = np.where((degree.ravel() > 0) & (degree.ravel() <= threshold))[0]
        hist = np.zeros(256, np.int64)
        first_hist = np.zeros(256, np.int64)
        burst256 = 0
        maximum = 0
        steps = 0
        for row in selected:
            positions = np.where(flat[row] != 0)[0]
            hist[positions] += panels
            first_hist[positions[0]] += panels
            burst256 += 256 * len(set(int(k) // 2 for k in positions)) * panels
            steps += len(positions) * panels
            maximum = max(maximum, int(np.abs(flat[row, positions]).max()))
        removed = len(selected) * panels
        assert route["eligible_high_vectors"] == removed
        assert route["dense_part_vectors"] == low_count + high_count
        assert route["remaining_part_vectors"] == low_count + high_count - removed
        assert (
            route["padded_vector_steps"] == steps
            and route["rhs_row_read_bytes"] == 128 * steps
        )
        assert route["maximum_high_coefficient"] == maximum
        assert route["conditional_aligned_burst_read_bytes"] == {
            "64": 128 * steps,
            "128": 128 * steps,
            "256": burst256,
        }
        assert (
            route["high_index_histogram"] == hist.tolist()
            and route["first_high_index_histogram"] == first_hist.tolist()
        )
    return q.size


def metrics(values, reference):
    difference = values.astype(np.float64) - reference.astype(np.float64)
    region = np.sum(difference**2, axis=(1, 2, 3))
    squared = float(region.sum())
    energy = float(np.sum(reference.astype(np.float64) ** 2, axis=(1, 2, 3)).sum())
    return (
        dict(
            sum_squared_error=squared,
            reference_squared_energy=energy,
            relative_l2=float(np.sqrt(squared / energy)) if energy else None,
            rmse=float(np.sqrt(squared / values.size)),
            maximum_absolute_error=float(np.abs(difference).max(initial=0)),
            output_values=values.size,
        ),
        region,
    )


def audit_operator(
    data,
    weight,
    bias,
    screen,
    adaptive,
    parent,
    precision,
    post,
    screen_arrays,
    adaptive_arrays,
):
    coefficient = subtile_inputs(torch.from_numpy(data["patches"]), 2).numpy()
    panels = screen["output_panels"]
    source_checked = 0
    encodings = {}
    for case in screen["cases"]:
        name = case["name"]
        bits = case["precision"]
        radix = case["radix"]
        old_key = ("a8" if name == "a8-nibble" else name) + "w8"
        golden = next(
            c
            for c in (precision["cases"] if bits in (8, 9, 10) else post["cases"])
            if c["key"] == old_key
        )
        assert case["inherited_operator_metrics"] == golden["metrics"]
        for g, group in enumerate(case["groups"]):
            source = coefficient[:, :, g * 256 : (g + 1) * 256]
            encoding = (
                encode(source, bits)
                if bits in (8, 9, 10)
                else encode_limit(source, bits)
            )
            assert array_identity(encoding.codes) == golden["groups"][g]["source_codes"]
            assert array_identity(encoding.steps) == golden["groups"][g]["source_steps"]
            source_checked += check_coverage_group(
                source, encoding, group, screen_arrays, f"{name}_g{g}_", radix, panels
            )
            if name in ("a8", "a9"):
                encodings[name, g] = encoding
        assert case["dense_part_vectors"] == sum(
            g["dense_part_vectors"] for g in case["groups"]
        )
    transformed = transform_weights(
        torch.from_numpy(weight), transforms(2, dtype=torch.float32)
    ).numpy()
    historic = next(c for c in parent["cases"] if c["key"] == "exact-producer-trim")
    weights = []
    for g, first in enumerate(range(0, weight.shape[1], 256)):
        e = encode_limit(transformed[:, first : first + 256].transpose(0, 2, 1), 127)
        rhs = e.codes.transpose(0, 2, 1)
        assert array_identity(rhs) == historic["groups"][g]["weight_codes"]
        assert array_identity(e.steps) == historic["groups"][g]["weight_steps"]
        assert historic["groups"][g]["prepared_digit_bank_bytes"] == 16 * panels * 32768
        weights.append((rhs, e.steps))
    checks = []
    for case in adaptive["cases"]:
        name = case["name"]
        accumulated = None
        dot_values = 0
        threshold = int(name.rsplit("s", 1)[1]) if name.startswith("adaptive9-s") else 0
        assert threshold in (0, 1, 2, 4, 8)
        for g, (group, (rhs, wstep)) in enumerate(
            zip(case["groups"], weights, strict=True)
        ):
            coarse, fine = encodings["a8", g], encodings["a9", g]
            if name == "fixed8":
                q = coarse.codes
                step = coarse.steps
                bits = np.full(step.shape, 8, np.uint8)
            elif name == "fixed9":
                q = fine.codes
                step = fine.steps
                bits = np.full(step.shape, 9, np.uint8)
            else:
                fine_high = (fine.codes + 128) // 256
                degree = np.sum(fine_high != 0, axis=-1)
                mask = (degree > 0) & (degree <= threshold)
                q = np.where(mask[:, :, None], fine.codes, coarse.codes).astype(
                    np.int32
                )
                step = np.where(mask, fine.steps, coarse.steps).astype(np.float32)
                bits = np.where(mask, 9, 8).astype(np.uint8)
                selection = group["selection"]
                assert (
                    selection["refined_rows"] == int(mask.sum())
                    and selection["total_rows"] == mask.size
                )
                assert selection["sparse_high_entries"] == int(degree[mask].sum())
            np.testing.assert_array_equal(
                adaptive_arrays[f"{name}_g{g}_precision"], bits
            )
            assert (
                array_identity(q) == group["source_codes"]
                and array_identity(step) == group["source_steps"]
            )
            assert array_identity(bits) == group["precision_identity"]
            oracle = (q.astype(np.float64) @ rhs.astype(np.float64)).astype(np.int32)
            assert array_identity(oracle) == group["integer_output_identity"]
            assert (
                array_identity(oracle.astype(np.float32))
                == group["fp32_group_identity"]
            )
            expected = route_ledger(q, panels, threshold)
            for key, value in expected.items():
                assert group[key] == value, key
            if threshold:
                assert group["matrix_high_vectors"] == 0
            part = oracle.astype(np.float32) * step[:, :, None]
            part = part * wstep[:, None, :]
            accumulated = part if accumulated is None else accumulated + part
            dot_values += oracle.size
        result = restore_products(torch.from_numpy(accumulated), 2).numpy()
        if bias is not None:
            result += bias[None, :, None, None]
        assert array_identity(result) == case["output_identity"]
        actual, region = metrics(result, data["reference_fp64"])
        assert actual == case["metrics"]
        np.testing.assert_array_equal(
            region, adaptive_arrays[name + "_region_error_squared"]
        )
        if name in ("fixed8", "fixed9"):
            key = "a8w8" if name == "fixed8" else "a9w8"
            assert (
                actual
                == next(c for c in precision["cases"] if c["key"] == key)["metrics"]
            )
        for key in (
            "issued_vectors",
            "matrix_low_vectors",
            "matrix_high_vectors",
            "sparse_correction_vectors",
            "padded_vector_correction_steps",
            "rhs_row_read_bytes",
        ):
            assert case[key] == sum(g[key] for g in case["groups"])
        checks.append(
            dict(
                name=name,
                fp32_group_values_checked=dot_values,
                final_values_checked=result.size,
                passed=True,
            )
        )
    return dict(coverage_code_values_checked=source_checked, cases=checks, passed=True)


def load_arrays(root, record):
    path = root / record["arrays"]
    assert digest(path) == record["arrays_sha256"]
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--adaptive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "audit_activation_high_correction.py",
            "audit_adaptive_winograd_headroom.py",
            "frozen_spatial_inputs.py",
            "one_sided_post_precision.py",
            "winograd_precision_control.py",
            "winograd_reference.py",
            "winograd_error_observer.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    screen = json.loads(args.coverage.read_text())
    adaptive = json.loads(args.adaptive.read_text())
    assert (
        screen["status"] == adaptive["status"] == "complete"
        and len(screen["operators"]) == len(adaptive["operators"]) == 48
    )
    assert (
        adaptive["coverage_report_sha256"] == digest(args.coverage)
        and screen["source_report_sha256"] == adaptive["source_report_sha256"]
    )
    parent_path = ROOT / screen["source_report"]
    assert digest(parent_path) == screen["source_report_sha256"]
    parent = json.loads(parent_path.read_text())
    precision_path = ROOT / parent["precision_report"]
    post_path = ROOT / parent["post_report"]
    assert (
        digest(precision_path) == parent["precision_report_sha256"]
        and digest(post_path) == parent["post_report_sha256"]
    )
    precision = json.loads(precision_path.read_text())
    post = json.loads(post_path.read_text())
    work_path = ROOT / precision["source_report"]
    assert digest(work_path) == precision["source_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = dict(
        status="running",
        **provenance,
        coverage_report=str(args.coverage.resolve().relative_to(ROOT)),
        coverage_report_sha256=digest(args.coverage),
        adaptive_report=str(args.adaptive.resolve().relative_to(ROOT)),
        adaptive_report_sha256=digest(args.adaptive),
        operators=[],
        limitations=[
            "Old loader, FP32-F2, quantizer/W8 and fixed inverse conventions are shared and bound to historical identities; no new coverage, selection or dot executor is imported.",
            "Verifies frozen outputs and declared packet/burst/work models, not physical bank layout, energy or full-network inference quality.",
        ],
    )
    for i, (identity, data, w, bias) in enumerate(operators(ROOT, work_path)):
        for record in (
            screen["operators"][i],
            adaptive["operators"][i],
            parent["operators"][i],
        ):
            assert (
                record["capture"],
                record["layer"],
                record["source_arrays_sha256"],
            ) == (
                identity["capture"],
                identity["layer"],
                identity["source_arrays_sha256"],
            )
        result = audit_operator(
            data,
            w,
            bias,
            screen["operators"][i],
            adaptive["operators"][i],
            parent["operators"][i],
            precision["operators"][i],
            post["operators"][i],
            load_arrays(ROOT, screen["operators"][i]),
            load_arrays(ROOT, adaptive["operators"][i]),
        )
        report["operators"].append(
            dict(capture=identity["capture"], layer=identity["layer"], **result)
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
