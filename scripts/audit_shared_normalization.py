"""Independent two-product source queries and exact dense receiving audit.

No shared source encoder, carrier, precision selector or sparse receiver is
imported. Historical transforms, W8 preparation and FP32 retirement are shared.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from audit_activation_high_correction import route_ledger
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from one_sided_post_precision import encode_limit
from probe_spatial_digit_quality import error_record
from winograd_error_observer import restore_products, subtile_inputs
from winograd_reference import transform_weights, transforms


ROOT = Path(__file__).resolve().parents[1]


def direct_source(source, scales, reciprocal):
    maximum = np.max(np.abs(source.astype(np.float64)), axis=-1)
    ideal = np.where(maximum > 0, maximum / 127, 1)
    expected_scale = ideal.astype(np.float32)
    expected_scale = np.where(
        expected_scale.astype(np.float64) < ideal,
        np.nextafter(expected_scale, np.float32(np.inf)),
        expected_scale,
    )
    assert scales.dtype == reciprocal.dtype == np.float32
    np.testing.assert_array_equal(scales, expected_scale)
    assert np.all(scales >= 2 * np.finfo(np.float32).tiny)
    expected_reciprocal = np.nextafter(np.float32(1) / scales, np.float32(0))
    np.testing.assert_array_equal(reciprocal, expected_reciprocal)
    normalized = np.multiply(source, reciprocal[..., None], dtype=np.float32)
    fine_normalized = np.multiply(
        source, np.ldexp(reciprocal, 1)[..., None], dtype=np.float32
    )
    coarse, fine = np.rint(normalized).astype(np.int32), np.rint(
        fine_normalized
    ).astype(np.int32)
    # Independent mathematical RTO of the already rounded normalized FP32 value.
    magnitude = np.abs(normalized.astype(np.float64) * 8)
    truncated = np.trunc(magnitude).astype(np.int16)
    sticky = (magnitude != truncated).astype(np.int16)
    carrier = (truncated | sticky) * np.where(normalized < 0, -1, 1).astype(np.int16)
    return coarse, fine, carrier


def check_group(source, weights, scales, reciprocal, record, *, threshold, fixed):
    coarse, fine, _ = direct_source(source, scales, reciprocal)
    degree = np.count_nonzero((fine + 128) // 256, axis=-1)
    chosen = (
        np.zeros(degree.shape, bool)
        if fixed
        else ((degree > 0) & (degree <= threshold))
    )
    codes = np.where(chosen[..., None], fine, coarse).astype(np.int32)
    steps = np.where(chosen, np.ldexp(scales, -1), scales).astype(np.float32)
    precision = np.where(chosen, 9, 8).astype(np.uint8)
    assert array_identity(codes) == record["source_codes"]
    assert array_identity(steps) == record["source_steps"]
    assert array_identity(precision) == record["precision_identity"]
    work = {}
    for plane in range(len(codes)):
        panels = sum(
            bool(np.any(weights[plane, :, first : first + 128]))
            for first in range(0, weights.shape[-1], 128)
        )
        for key, value in route_ledger(
            codes[plane : plane + 1], panels, threshold
        ).items():
            if key == "threshold":
                continue
            work[key] = (
                max(work.get(key, 0), value)
                if key == "maximum_sparse_coefficient"
                else work.get(key, 0) + value
            )
    for key in (
        "matrix_low_vectors",
        "matrix_high_vectors",
        "issued_vectors",
        "sparse_correction_vectors",
        "padded_vector_correction_steps",
        "rhs_row_read_bytes",
        "source_sparse_rows",
        "source_sparse_entries",
    ):
        assert record[key] == work[key], key
    assert record["matrix_high_vectors"] == 0
    integer = (codes.astype(np.float64) @ weights.astype(np.float64)).astype(np.int32)
    assert array_identity(integer) == record["integer_output_identity"]
    result = integer.astype(np.float32)
    assert array_identity(result) == record["fp32_group_identity"]
    return result * steps[..., None], source.size, integer.size


def check_frontend(source, scales, reciprocal, record):
    _, fine, carrier = direct_source(source, scales, reciprocal)
    assert array_identity(source) == record["source_identity"]
    assert array_identity(scales) == record["coarse_scales"]
    assert array_identity(reciprocal) == record["reciprocals"]
    assert array_identity(carrier) == record["carrier"]
    rows = scales.size
    expected = dict(
        current_range_values=source.size,
        reciprocal_values=rows,
        fp32_normalization_products=source.size,
        normalized_fp32_bit_decoded_values=source.size,
        integer_query_values=2 * source.size,
        actual_carrier_container_bytes=2 * source.size,
        proposed_packed_carrier_bytes=rows * ((11 * source.shape[-1] + 7) // 8),
        reference_normalized_array_bytes=4 * source.size,
        reference_candidate_code_bytes=8 * source.size,
        source_rows=rows,
        direct_query_words_checked=2 * source.size,
    )
    for key, value in expected.items():
        assert record[key] == value, key
    return np.count_nonzero((fine + 128) // 256, axis=-1).astype(np.uint16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = args.source.resolve()
    source = json.loads(path.read_text())
    assert source["status"] == "complete"
    for name, sha in source["source_sha256"].items():
        assert digest(ROOT / "scripts" / name) == sha, name
    work_path = ROOT / source["work_report"]
    assert digest(work_path) == source["work_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **source_provenance(
            ROOT,
            (
                Path(__file__).name,
                "audit_activation_high_correction.py",
                "array_evidence_audit.py",
                "experiment_evidence.py",
                "frozen_spatial_inputs.py",
                "one_sided_post_precision.py",
                "probe_spatial_digit_quality.py",
                "winograd_error_observer.py",
                "winograd_reference.py",
            ),
        ),
        source_report=str(path.relative_to(ROOT)),
        source_sha256_report=digest(path),
        operators=[],
        limitations=[
            "Independent direct source products, mathematical normalized RTO and dense integer receiver reconstruction; historical transforms/W8/retirement are shared.",
            "No independent changed network trajectory, physical frontend, energy or novelty validation.",
        ],
    )
    for index, (identity, data, weight, bias) in enumerate(operators(ROOT, work_path)):
        row = source["operators"][index]
        assert all(row[key] == value for key, value in identity.items())
        attachment = ROOT / row["arrays"]
        assert digest(attachment) == row["arrays_sha256"]
        coefficient = subtile_inputs(torch.from_numpy(data["patches"]), 2).numpy()
        transformed = transform_weights(
            torch.from_numpy(weight), transforms(2, dtype=torch.float32)
        ).numpy()
        prepared = []
        for first in range(0, coefficient.shape[-1], 256):
            encoding = encode_limit(
                transformed[:, first : first + 256].transpose(0, 2, 1), 127
            )
            prepared.append(
                (encoding.codes.transpose(0, 2, 1).astype(np.int8), encoding.steps)
            )
        values_checked = products_checked = frontend_checked = 0
        with np.load(attachment, allow_pickle=False) as saved:
            for group, (weights, _) in enumerate(prepared):
                values = coefficient[:, :, group * 256 : group * 256 + weights.shape[1]]
                degree = check_frontend(
                    values,
                    saved[f"g{group}_coarse_scales"],
                    saved[f"g{group}_reciprocals"],
                    row["frontend"][group],
                )
                np.testing.assert_array_equal(degree, saved[f"g{group}_fine_degree"])
                frontend_checked += values.size
            for case in row["cases"]:
                if not case["name"].startswith("shared-"):
                    assert case["historical_match"]
                    assert case["metrics"]["sum_squared_error"] == float(
                        saved[case["name"] + "_region_error_squared"].sum()
                    )
                    continue
                fixed = case["name"] == "shared-fixed8"
                threshold = 0 if fixed else int(case["name"].rsplit("s", 1)[1])
                accumulated = None
                for group, (weights, weight_step) in enumerate(prepared):
                    values = coefficient[
                        :, :, group * 256 : group * 256 + weights.shape[1]
                    ]
                    partial, count, products = check_group(
                        values,
                        weights,
                        saved[f"g{group}_coarse_scales"],
                        saved[f"g{group}_reciprocals"],
                        case["groups"][group],
                        threshold=threshold,
                        fixed=fixed,
                    )
                    partial *= weight_step[:, None, :]
                    accumulated = (
                        partial if accumulated is None else accumulated + partial
                    )
                    values_checked += count
                    products_checked += products
                result = restore_products(torch.from_numpy(accumulated), 2).numpy()
                if bias is not None:
                    result += bias[None, :, None, None]
                assert array_identity(result) == case["output_identity"]
                metrics, regions = error_record(result, data["reference_fp64"])
                assert metrics == case["metrics"]
                np.testing.assert_array_equal(
                    regions, saved[case["name"] + "_region_error_squared"]
                )
        report["operators"].append(
            dict(
                capture=identity["capture"],
                layer=identity["layer"],
                source_queries_checked=values_checked,
                integer_outputs_checked=products_checked,
                frontend_values_checked=frontend_checked,
                passed=True,
            )
        )
    assert len(report["operators"]) == 48
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
