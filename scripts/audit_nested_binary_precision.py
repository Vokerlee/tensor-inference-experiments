"""Independent direct-rounding and dense-integer audit of binary source queries.

Imports no new carrier, binary encoder, selector or sparse receiver. Shares the
bound historical FP32 transforms, prepared W8 convention and output retirement.
Dense validation products are offline checks, never runtime overhead estimates.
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


def check_group(source, weights, exponents, record, *, threshold, fixed):
    assert exponents.dtype == np.int16 and exponents.shape == source.shape[:-1]
    assert np.all((exponents >= -125) & (exponents <= 120))
    step = np.ldexp(np.ones(exponents.shape, np.float32), exponents)
    maximum = np.max(np.abs(source.astype(np.float64)), axis=-1)
    assert np.all(step.astype(np.float64) * 254 >= maximum)
    can_halve = (maximum > 0) & (exponents > -125)
    assert np.all((step.astype(np.float64) * 127)[can_halve] < maximum[can_halve])
    assert np.all(exponents[maximum == 0] == 0)
    fine = np.rint(source.astype(np.float64) / step[..., None]).astype(np.int32)
    coarse_step = step * np.float32(2)
    coarse = np.rint(source.astype(np.float64) / coarse_step[..., None]).astype(
        np.int32
    )
    degree = np.count_nonzero((fine + 128) // 256, axis=-1)
    chosen = (
        np.zeros(degree.shape, bool)
        if fixed
        else ((degree > 0) & (degree <= threshold))
    )
    codes = np.where(chosen[..., None], fine, coarse).astype(np.int32)
    scales = np.where(chosen, step, coarse_step).astype(np.float32)
    precision = np.where(chosen, 9, 8).astype(np.uint8)
    assert array_identity(codes) == record["source_codes"]
    assert array_identity(scales) == record["source_steps"]
    assert array_identity(precision) == record["precision_identity"]
    work = {}
    for plane in range(len(codes)):
        panels = sum(
            bool(np.any(weights[plane, :, first : first + 128]))
            for first in range(0, weights.shape[-1], 128)
        )
        counts = route_ledger(codes[plane : plane + 1], panels, threshold)
        for key, value in counts.items():
            if key == "threshold":
                continue
            if key == "maximum_sparse_coefficient":
                work[key] = max(work.get(key, 0), value)
            else:
                work[key] = work.get(key, 0) + value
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
    return result * scales[..., None], source.size, integer.size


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
    output.relative_to(ROOT)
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
            "Independent direct binary source rounding and dense integer receiver reconstruction; historical FP32 transforms, W8 preparation and retirement are shared.",
            "No independent complete-network trajectory, physical memory, energy or novelty validation.",
        ],
    )
    for index, (identity, data, weight, bias) in enumerate(operators(ROOT, work_path)):
        row = source["operators"][index]
        assert all(row[key] == value for key, value in identity.items())
        arrays = ROOT / row["arrays"]
        assert digest(arrays) == row["arrays_sha256"]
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
        values_checked = products_checked = 0
        with np.load(arrays, allow_pickle=False) as saved:
            for case in row["cases"]:
                if not case["name"].startswith("binary-"):
                    assert case["historical_match"]
                    assert case["metrics"]["sum_squared_error"] == float(
                        saved[case["name"] + "_region_error_squared"].sum()
                    )
                    continue
                fixed = case["name"] == "binary-fixed8"
                threshold = 0 if fixed else int(case["name"].rsplit("s", 1)[1])
                accumulated = None
                for group, (weights, weight_step) in enumerate(prepared):
                    value = coefficient[
                        :, :, group * 256 : group * 256 + weights.shape[1]
                    ]
                    partial, count, products = check_group(
                        value,
                        weights,
                        saved[f"g{group}_exponents"],
                        case["groups"][group],
                        threshold=threshold,
                        fixed=fixed,
                    )
                    partial = partial * weight_step[:, None, :]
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
