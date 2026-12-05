"""Independent full-array replay of regional integer outputs and FP32 retirement.

No producer transforms, execution, tile assembly or quality helper is imported.
Direct spatial windows use channel-major FP64 dots; physical-partial controls
use a separate tap-major row-major lowering and bounded FP32 dots.
"""

import argparse
import hashlib
import json
from pathlib import Path
import resource

import numpy as np
from safetensors import safe_open

from array_evidence_audit import array_identity, digest
from audit_spatial_affine_winograd import encode
from experiment_evidence import local_checkpoint, save_report, source_provenance
from spatial_current_work_audit import current_work


ROOT = Path(__file__).resolve().parents[1]


def encode_current(values, kind):
    """Independent stated FP32 linear formula or the existing independent POT."""
    if kind == "pot":
        codes, exponent = encode(values, 8)
        step = np.ldexp(np.ones(len(values), np.float32), exponent)
        return codes, step, exponent, 0
    if kind != "linear":
        raise ValueError("unsupported encoding")
    maximum = np.max(np.abs(values).reshape(len(values), -1), axis=1)
    with np.errstate(under="ignore"):
        least = np.nextafter(np.float32(0), np.float32(1))
        raw = np.divide(maximum, np.float32(127), dtype=np.float32)
        step = np.where(maximum == 0, np.float32(1), np.where(raw == 0, least, raw))
        ratio = np.divide(
            values,
            step.reshape((len(values),) + (1,) * (values.ndim - 1)),
            dtype=np.float32,
        )
    rounded = np.rint(ratio)
    assert np.isfinite(rounded).all() and np.abs(rounded).max(initial=0) <= 127
    return rounded.astype(np.int8), step, None, int(((maximum > 0) & (raw == 0)).sum())


def audit_arrays(
    patches,
    weights,
    bias,
    arrays,
    *,
    source_encoding="pot",
    weight_encoding="pot",
    execution=None,
    legacy=False
):
    regions, channels = patches.shape[:2]
    outputs = len(weights)
    groups = (channels + 255) // 256
    stored = arrays["integer_group_outputs"]
    assert (
        stored.shape == (groups, 4 * regions, outputs, 2, 2)
        and stored.dtype == np.int32
    )
    integer_retired = np.zeros((regions, outputs, 4, 4), np.float32)
    physical_retired = np.zeros_like(integer_retired)
    for group, start in enumerate(range(0, channels, 256)):
        source, ss, se, sclamp = encode_current(
            patches[:, start : start + 256], source_encoding
        )
        kernel, ws, we, wclamp = encode_current(
            weights[:, start : start + 256], weight_encoding
        )
        for prefix, steps, exponent in [("source", ss, se), ("weight", ws, we)]:
            if exponent is None:
                assert prefix + "_exponents" not in arrays
            else:
                np.testing.assert_array_equal(
                    arrays[prefix + "_exponents"][group], exponent
                )
            if prefix + "_steps" in arrays:
                assert arrays[prefix + "_steps"].dtype == np.float32
                np.testing.assert_array_equal(arrays[prefix + "_steps"][group], steps)
            else:
                assert legacy

        def retire(values):
            if source_encoding == weight_encoding == "pot":
                return np.ldexp(
                    values.astype(np.float32),
                    se[:, None, None, None] + we[None, :, None, None],
                )
            scaled = values.astype(np.float32) * ss[:, None, None, None]
            return scaled * ws[None, :, None, None]

        if execution is not None:
            for row in [r for r in execution if r["group"] == group]:
                expected = current_work(source, kernel, row["source_mode"])
                for key, value in expected.items():
                    if legacy and key not in row:
                        continue
                    assert row[key] == value, (key, row.get(key), value)
                assert row["source_code_identity"] == array_identity(source) and row[
                    "weight_code_identity"
                ] == array_identity(kernel)
                if not legacy:
                    assert row["source_step_identity"] == array_identity(ss) and row[
                        "weight_step_identity"
                    ] == array_identity(ws)
                    assert (
                        row["source_minimum_step_clamped_groups"] == sclamp
                        and row["weight_minimum_step_clamped_groups"] == wclamp
                    )
                    shared = source_encoding == weight_encoding == "pot"
                    assert row["parent_pot_work_matched"] == shared
                    assert row["group_retirement_fp32_multiplications"] == (
                        0 if shared else 2 * regions * 16 * outputs
                    )
                    assert row["group_retirement_power2_scales"] == (
                        regions * 16 * outputs if shared else 0
                    )
        windows = np.lib.stride_tricks.sliding_window_view(
            source, (3, 3), axis=(-2, -1)
        )
        channel_major = windows.transpose(0, 2, 3, 1, 4, 5).reshape(regions * 16, -1)
        dense = (
            channel_major.astype(np.float64)
            @ kernel.reshape(outputs, -1).astype(np.float64).T
        )
        assert np.equal(dense, np.rint(dense)).all()
        expected = (
            dense.reshape(regions, 4, 4, outputs).transpose(0, 3, 1, 2).astype(np.int32)
        )
        actual = np.empty_like(expected)
        for r in range(regions):
            for tile, (y, x) in enumerate(((0, 0), (0, 2), (2, 0), (2, 2))):
                actual[r, :, y : y + 2, x : x + 2] = stored[group, 4 * r + tile]
        np.testing.assert_array_equal(actual, expected)
        integer_retired += retire(expected)
        # A distinct full4x4 output row order and tap/channel flattening.
        tap_major = windows.transpose(0, 2, 3, 4, 5, 1).reshape(regions * 16, -1)
        coefficients = kernel.transpose(2, 3, 1, 0).reshape(-1, outputs)
        for first in range(0, tap_major.shape[1], 256):
            partial = tap_major[:, first : first + 256].astype(
                np.float32
            ) @ coefficients[first : first + 256].astype(np.float32)
            assert np.equal(partial, np.rint(partial)).all()
            partial = partial.reshape(regions, 4, 4, outputs).transpose(0, 3, 1, 2)
            physical_retired += retire(partial)
    if bias is not None:
        integer_retired += bias[None, :, None, None]
        physical_retired += bias[None, :, None, None]
    for name, value in [
        ("group_retired_fp32", integer_retired),
        ("direct_partial_fp32", physical_retired),
    ]:
        assert arrays[name].dtype == np.float32 and arrays[name].shape == value.shape
        assert arrays[name].tobytes() == value.tobytes(), name
    difference = integer_retired.astype(np.float64) - physical_retired.astype(
        np.float64
    )
    return dict(
        integer_group_values_checked=stored.size,
        retired_values_checked=2 * integer_retired.size,
        byte_identical=integer_retired.tobytes() == physical_retired.tobytes(),
        different_values=int(np.count_nonzero(difference)),
        maximum_absolute_difference=float(np.abs(difference).max(initial=0)),
        sum_squared_difference=float(np.square(difference).sum()),
    )


def audit_metrics(record, arrays, native):
    reference = native["reference_fp64"].astype(np.float64)
    energy = (reference * reference).sum((1, 2, 3))
    np.testing.assert_allclose(
        arrays["reference_region_squared_energy"], energy, rtol=1e-12, atol=0
    )
    for row in record["metrics"]:
        name = row["case"]
        values = arrays[name] if name in arrays else native[name]
        difference = values.astype(np.float64) - reference
        sse = np.sum(difference * difference, axis=(1, 2, 3))
        np.testing.assert_allclose(
            arrays[name + "-region_squared_error"], sse, rtol=1e-12, atol=0
        )
        total = float(sse.sum())
        norm = float(energy.sum())
        expected = dict(
            sum_squared_error=total,
            reference_squared_energy=norm,
            relative_l2=float(np.sqrt(total / norm)) if norm else None,
            rmse=float(np.sqrt(total / values.size)),
            maximum_absolute_error=float(np.abs(difference).max(initial=0)),
            output_values=values.size,
        )
        for key, value in expected.items():
            if value is None:
                assert row[key] is None
            else:
                np.testing.assert_allclose(row[key], value, rtol=1e-12, atol=0)
    return len(record["metrics"])


def run(args):
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "audit_spatial_affine_winograd.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
            "spatial_current_work_audit.py",
            "spatial_digit_audit.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete"
    work_path = ROOT / source["source_report"]
    assert digest(work_path) == source["source_report_sha256"]
    work = json.loads(work_path.read_text())
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        scope=__doc__,
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        operators=[],
        limitations=[
            "Full frozen-array integer/dequantization/metric replay, not modified whole-network or device arithmetic validation",
            "Canonical integer group arrays are preserved once; all source-mode execution checks in the producer share those exact values",
            "Current-code work is independently rederived; only POT/POT is also rebound to earlier masks; this is not physical target scheduling",
            "No quality distribution, energy or target-cycle claim follows from these two reused decoder inputs",
        ]
    )
    save_report(args.output / "report.json", report)
    for ci, parent in enumerate(work["captures"]):
        capture_path = ROOT / parent["report"]
        assert digest(capture_path) == parent["sha256"]
        capture = json.loads(capture_path.read_text())
        ck = parent["checkpoint"]
        folder = local_checkpoint(ck["repository"], ck["revision"])
        wp = folder / "vae/diffusion_pytorch_model.safetensors"
        assert (
            digest(wp) == ck["files_sha256"]["vae/diffusion_pytorch_model.safetensors"]
        )
        with safe_open(wp, framework="pt", device="cpu") as archive:
            for record in [r for r in source["operators"] if r["capture"] == ci]:
                old = next(
                    r for r in capture["operators"] if r["layer"] == record["layer"]
                )
                masks = next(
                    r
                    for r in work["operators"]
                    if r["capture"] == ci and r["layer"] == record["layer"]
                )
                original_path = capture_path.parent / old["arrays"]
                assert (
                    digest(original_path)
                    == record["source_arrays_sha256"]
                    == old["arrays_sha256"]
                )
                path = ROOT / record["arrays"]
                assert digest(path) == record["arrays_sha256"]
                prefix = "decoder." + record["layer"]
                weights = (
                    archive.get_tensor(prefix + ".weight").bfloat16().float().numpy()
                )
                assert (
                    hashlib.sha256(weights.tobytes()).hexdigest()
                    == record["weight_fp32_sha256"]
                )
                bias = None
                if record["bias_fp32_sha256"] is not None:
                    bias = (
                        archive.get_tensor(prefix + ".bias").bfloat16().float().numpy()
                    )
                    assert (
                        hashlib.sha256(bias.tobytes()).hexdigest()
                        == record["bias_fp32_sha256"]
                    )
                with np.load(path, allow_pickle=False) as data, np.load(
                    original_path, allow_pickle=False
                ) as native:
                    patches = native["patches"]
                    contract = source.get("quantization_contract", {})
                    source_encoding = contract.get("source_encoding", "pot")
                    weight_encoding = contract.get("weight_encoding", "pot")
                    checked = audit_arrays(
                        patches,
                        weights,
                        bias,
                        data,
                        source_encoding=source_encoding,
                        weight_encoding=weight_encoding,
                        execution=record["execution"],
                        legacy=not contract,
                    )
                    metrics = audit_metrics(record, data, native)
                    for key, value in record["integer_vs_partial_fp32"].items():
                        assert checked[key] == value
                    for row in record["execution"]:
                        group = row["group"]
                        mode = row["source_mode"]
                        original = next(
                            r
                            for r in masks["rows"]
                            if r["group"] == group
                            and r["source_mode"] == mode
                            and r["factored_endpoints"]
                            and r["weight_mode"] == "none"
                        )
                        assert row["integer_output_identity"] == array_identity(
                            data["integer_group_outputs"][group]
                        )
                        assert (
                            row["integer_values_checked"]
                            == data["integer_group_outputs"][group].size
                        )
                        if source_encoding == weight_encoding == "pot":
                            assert (
                                row["issued_vectors"]
                                == original["selected_core_and_fallback_vectors"]
                                and row["direct_vectors"] == original["direct_vectors"]
                                and row["fast_rows"] == original["selected_tile_panels"]
                            )
                            assert (
                                np.array(row["digit_pair_vectors"]).ravel().tolist()
                                == original[
                                    "low_low_low_high_high_low_high_high_selected_vectors"
                                ]
                            )
                report["operators"].append(
                    dict(
                        capture=ci,
                        layer=record["layer"],
                        passed=True,
                        **checked,
                        quality_cases=metrics,
                        arrays=record["arrays"],
                        arrays_sha256=record["arrays_sha256"]
                    )
                )
                save_report(args.output / "report.json", report)
                print(
                    ci,
                    record["layer"],
                    "full integer/FP32/bias/quality replay complete",
                    flush=True,
                )
    report.update(
        status="complete",
        integer_group_values_checked=sum(
            x["integer_group_values_checked"] for x in report["operators"]
        ),
        retired_values_checked=sum(
            x["retired_values_checked"] for x in report["operators"]
        ),
        quality_cases=sum(x["quality_cases"] for x in report["operators"]),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(args.output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        path = args.output / "report.json"
        if path.is_file():
            report = json.loads(path.read_text())
            report.update(status="failed", failure=repr(error))
            save_report(path, report)
        raise


if __name__ == "__main__":
    main()
