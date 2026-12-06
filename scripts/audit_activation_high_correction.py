"""Independent coarse-source and dot replay; no new encoder/executor imported.

Shares the old frozen loader, prepared-W8 convention and fixed FP32 inverse.
Their identities are bound to historical h6 outputs. Alignment, normalization,
route ledgers and dot products are independently reconstructed here.
"""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from audit_adaptive_winograd_headroom import header_oracle, transform_axis
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from one_sided_post_precision import encode_limit
from winograd_error_observer import restore_products
from winograd_reference import transform_weights, transforms


ROOT = Path(__file__).resolve().parents[1]


def canonical_source(patches, h):
    _, codes, e, _, _, _ = header_oracle(patches)
    live = np.any(codes != 0, axis=-1)
    lower = np.where(live, e, 10000).min(-1)
    upper = np.where(live, e, -10000).max(-1)
    common = np.where(live.any(-1), np.maximum(lower, upper - h), 0)
    aligned = np.rint(
        np.ldexp(codes.astype(np.float64), e[..., None] - common[..., None, None])
    ).astype(np.int32)
    m, g = aligned.shape[:2]
    image = aligned.reshape(m, g, 2, 4, 4, 128).transpose(0, 1, 2, 5, 3, 4)
    wide = transform_axis(transform_axis(image).swapaxes(-1, -2)).swapaxes(-1, -2)
    wide = wide.transpose(4, 5, 0, 1, 2, 3).reshape(16, m, g, 256).copy()
    exponents = np.broadcast_to(common[None], wide.shape[:-1]).astype(np.int32).copy()
    nonzero = np.any(wide != 0, axis=-1)
    for _ in range(15):
        divisible = nonzero & np.all((wide % 2) == 0, axis=-1)
        wide = np.where(divisible[..., None], wide // 2, wide)
        exponents += divisible.astype(np.int32)
    exponents = np.where(nonzero, exponents, 0).astype(np.int32)
    # Independent explicit region -> subtile-major ordering.
    r = len(patches)
    wide = wide.reshape(16, r, 4, g, 256).swapaxes(1, 2).reshape(16, m, g * 256)
    exponents = exponents.reshape(16, r, 4, g).swapaxes(1, 2).reshape(16, m, g)
    return wide, exponents


def route_ledger(left, panels, threshold):
    high = (left + 128) // 256
    low = left - high * 256
    counts = np.count_nonzero(high, axis=-1)
    sparse = (counts > 0) & (counts <= threshold)
    dense = counts > threshold
    rows = int(sparse.sum())
    entries = int(counts[sparse].sum())
    low_rows = int(np.any(low != 0, axis=-1).sum())
    return dict(
        threshold=threshold,
        matrix_low_vectors=low_rows * panels,
        matrix_high_vectors=int(dense.sum()) * panels,
        issued_vectors=(low_rows + int(dense.sum())) * panels,
        sparse_correction_vectors=rows * panels,
        padded_vector_correction_steps=entries * panels,
        rhs_row_read_bytes=128 * entries * panels,
        maximum_sparse_coefficient=int(np.abs(high[sparse]).max(initial=0)),
        prepared_weight_panels=left.shape[0] * panels,
        source_high_values_observed=left.size,
        source_sparse_rows=rows,
        source_sparse_entries=entries,
        source_sparse_count_and_entry_bytes=2 * rows + 2 * entries,
    )


def audit_case(patches, weight, bias, reference, case, historic, saved_errors):
    codes, e = canonical_source(patches, case["headroom"])
    transformed_weights = transform_weights(
        torch.from_numpy(weight), transforms(2, dtype=torch.float32)
    ).numpy()
    accumulated = None
    values_checked = 0
    for index, group in enumerate(case["groups"]):
        first = index * 256
        last = min(first + 256, weight.shape[1])
        encoding = encode_limit(
            transformed_weights[:, first:last].transpose(0, 2, 1), 127
        )
        rhs = encoding.codes.transpose(0, 2, 1)
        assert array_identity(rhs) == historic["groups"][index]["weight_codes"]
        assert (
            array_identity(encoding.steps) == historic["groups"][index]["weight_steps"]
        )
        left = codes[:, :, first:last]
        assert array_identity(left) == group["source_code_identity"]
        assert array_identity(e[:, :, index]) == group["source_exponent_identity"]
        assert array_identity(rhs.astype(np.int8)) == group["weight_code_identity"]
        assert array_identity(encoding.steps) == group["weight_step_identity"]
        dot = (left.astype(np.float64) @ rhs.astype(np.float64)).astype(np.int32)
        assert array_identity(dot) == group["integer_oracle_identity"]
        partial = dot.astype(np.float32)
        panels = (rhs.shape[-1] + 127) // 128
        assert (
            historic["groups"][index]["prepared_digit_bank_bytes"]
            == 16 * panels * 32768
        )
        for route in group["routes"]:
            expected = route_ledger(left, panels, route["threshold"])
            for key, value in expected.items():
                assert route[key] == value, key
            assert route["fp32_output_identity"] == array_identity(partial)
            values_checked += partial.size
        partial = np.ldexp(partial, e[:, :, index, None]) * encoding.steps[:, None, :]
        accumulated = partial if accumulated is None else accumulated + partial
    values = restore_products(torch.from_numpy(accumulated), 2).numpy()
    if bias is not None:
        values += bias[None, :, None, None]
    assert array_identity(values) == case["output_identity"]
    error = values.astype(np.float64) - reference.astype(np.float64)
    region = np.sum(error**2, axis=(1, 2, 3))
    energy = float(np.sum(reference.astype(np.float64) ** 2, axis=(1, 2, 3)).sum())
    squared = float(region.sum())
    metrics = dict(
        sum_squared_error=squared,
        reference_squared_energy=energy,
        relative_l2=float(np.sqrt(squared / energy)) if energy else None,
        rmse=float(np.sqrt(squared / values.size)),
        maximum_absolute_error=float(np.abs(error).max(initial=0)),
        output_values=values.size,
    )
    assert metrics == case["metrics"]
    np.testing.assert_array_equal(region, saved_errors)
    assert (
        case["all_route_group_outputs_bit_identical"]
        and case["all_route_final_outputs_bit_identical"]
    )
    if case["headroom"] == 6:
        assert (
            array_identity(values) == historic["output_identity"]
            and metrics == historic["metrics"]
        )
    return dict(
        headroom=case["headroom"],
        fp32_group_values_checked=values_checked,
        source_code_values_checked=codes[:, :, : weight.shape[1]].size,
        final_values_checked=values.size,
        output_identity=array_identity(values),
        passed=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "audit_adaptive_winograd_headroom.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
            "frozen_spatial_inputs.py",
            "one_sided_post_precision.py",
            "winograd_reference.py",
            "winograd_error_observer.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete" and len(source["operators"]) == 48
    old_path = ROOT / source["source_report"]
    assert digest(old_path) == source["source_report_sha256"]
    parent = json.loads(old_path.read_text())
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
            "Old input loader, prepared-weight numerical convention and fixed inverse are shared; no new source encoder, headroom selector or sparse executor is imported.",
            "Verifies frozen local outputs and declared service counts, not a local-memory schedule, target energy or full-network inference quality.",
        ],
    )
    for index, (identity, data, weight, bias) in enumerate(operators(ROOT, work_path)):
        current = source["operators"][index]
        old = parent["operators"][index]
        for key in identity:
            assert current[key] == identity[key]
        historic = next(c for c in old["cases"] if c["key"] == "exact-producer-trim")
        path = ROOT / current["arrays"]
        assert digest(path) == current["arrays_sha256"]
        with np.load(path, allow_pickle=False) as archive:
            checks = [
                audit_case(
                    data["patches"],
                    weight,
                    bias,
                    data["reference_fp64"],
                    case,
                    historic,
                    archive[f"h{case['headroom']}_region_error_squared"],
                )
                for case in current["cases"]
            ]
        record = dict(
            capture=identity["capture"],
            layer=identity["layer"],
            cases=checks,
            passed=True,
        )
        report["operators"].append(record)
        save_report(output / "report.json", report)
        print(
            json.dumps(dict(operator=index, layer=identity["layer"], passed=True)),
            flush=True,
        )
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - start,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
