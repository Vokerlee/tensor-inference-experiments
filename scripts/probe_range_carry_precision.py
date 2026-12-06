"""Execute range-gated sparse A9 over the stronger zero-point8 baseline."""

import argparse
from itertools import product
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from post_affine_control import encode as coarse_encode
from probe_activation_high_correction import encoded_weights
from probe_post_affine_control import SOURCES as OLD_SOURCES, affine_policy
from probe_opportunistic_precision import execute_policy
from probe_spatial_digit_quality import error_record
from range_carry_precision import GAINS, THRESHOLDS, multiply, select
from winograd_error_observer import restore_products, subtile_inputs
from winograd_precision_control import encode


ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys((Path(__file__).name, "range_carry_precision.py", *OLD_SOURCES))
)


def key(threshold, gain):
    return f"range-carry-t{threshold}-g{gain:g}"


def execute(coefficient, prepared, weights, bias, threshold, gain, saved):
    accumulated = None
    groups = []
    name = key(threshold, gain)
    for g, ((coarse, fine), (weight, weight_step)) in enumerate(
        zip(prepared, weights, strict=True)
    ):
        value = coefficient[:, :, g * 256 : (g + 1) * 256]
        selection = select(value, coarse, fine, threshold=threshold, gain=gain)
        part, integer, work = multiply(selection, weight, threshold=threshold)
        saved[f"{name}_g{g}_refined"] = selection.refined
        gate_key = f"gain{gain:g}_g{g}_eligible"
        if gate_key in saved:
            np.testing.assert_array_equal(saved[gate_key], selection.gain_eligible)
        saved[gate_key] = selection.gain_eligible
        old_degree = saved.setdefault(f"g{g}_fine_degree", selection.fine_degree)
        np.testing.assert_array_equal(old_degree, selection.fine_degree)
        decoded = (
            selection.codes.astype(np.float64) + selection.centers[..., None]
        ) * selection.steps[..., None]
        source_error = float(
            np.sum((decoded - value.astype(np.float64)) ** 2, axis=-1).sum()
        )
        groups.append(
            dict(
                source_codes=array_identity(selection.codes),
                source_steps=array_identity(selection.steps),
                source_centers=array_identity(selection.centers),
                refined_identity=array_identity(selection.refined),
                integer_output_identity=array_identity(integer),
                fp32_source_retirement_identity=array_identity(part),
                ideal_source_error_squared=source_error,
                selection=selection.statistics,
                **work,
            )
        )
        part = part * weight_step[:, None, :]
        accumulated = part if accumulated is None else accumulated + part
    output = restore_products(torch.from_numpy(accumulated), 2).numpy()
    if bias is not None:
        output += bias[None, :, None, None]
    assert np.isfinite(output).all()
    return output, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--affine", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    affine = json.loads(args.affine.read_text())
    audit = json.loads(args.audit.read_text())
    assert affine["status"] == audit["status"] == "complete"
    assert audit["source_report_sha256"] == digest(args.affine)
    adaptive_path = ROOT / affine["adaptive_report"]
    assert digest(adaptive_path) == affine["adaptive_report_sha256"]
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
        affine_report=str(args.affine.resolve().relative_to(ROOT)),
        affine_report_sha256=digest(args.affine),
        audit_report=str(args.audit.resolve().relative_to(ROOT)),
        audit_report_sha256=digest(args.audit),
        operators=[],
        limitations=[
            "Same48 frozen sources/W8/fixed inverse, global thresholds, no activation calibration or additional receiving selector matrix product.",
            "Gain gate compares containing FP32 coarse step >= rounded FP32(gain*fine step); it is a range-resolution proxy, not a quality certificate.",
            "Reference prepares both encodings once for the sweep. Per-policy lazy frontend visits/trial storage are declared projected work, not an implemented streaming encoder or measured cycles.",
            "I32 LOW/HIGH/offset merge before the FP32 source scale is a proposed integrated retirement path; the Python reference performs exact conversion checks.",
            "One LOW I8 vector per active source row; sparse gathers, offset operations, fixed sums, packet metadata, observer/encoding and queues remain additional.",
            "Signedness, zero-product gating, partial-forwarding dataflow, target memory ports, physical energy and complete-network quality require separate controls.",
        ],
    )
    for i, (identity, data, weight, bias) in enumerate(operators(ROOT, work_path)):
        old = affine["operators"][i]
        assert all(old[k] == v for k, v in identity.items())
        assert audit["operators"][i]["passed"]
        historic = next(
            c
            for c in parent["operators"][i]["cases"]
            if c["key"] == "exact-producer-trim"
        )
        weights = encoded_weights(weight, historic["groups"])
        coefficient = subtile_inputs(torch.from_numpy(data["patches"]), 2).numpy()
        prepared = []
        symmetric = []
        saved = {}
        z_golden = next(c for c in old["cases"] if c["name"] == "zero-point8")
        f_golden = next(c for c in old["cases"] if c["name"] == "fixed9")
        for g, first in enumerate(range(0, coefficient.shape[-1], 256)):
            value = coefficient[:, :, first : first + 256]
            coarse, fine = coarse_encode(value, mode="zero-point8"), encode(value, 9)
            prepared.append((coarse, fine))
            symmetric.append((encode(value, 8), fine))
            assert array_identity(coarse.codes) == z_golden["groups"][g]["source_codes"]
            assert (
                array_identity(coarse.centers)
                == z_golden["groups"][g]["source_centers"]
            )
            assert array_identity(coarse.steps) == z_golden["groups"][g]["source_steps"]
            assert array_identity(fine.codes) == f_golden["groups"][g]["source_codes"]
            assert array_identity(fine.steps) == f_golden["groups"][g]["source_steps"]
            saved[f"g{g}_coarse_steps"], saved[f"g{g}_coarse_centers"] = (
                coarse.steps,
                coarse.centers,
            )
            saved[f"g{g}_fine_steps"] = fine.steps
        cases = []
        for policy in (("fixed8", 8, 0), ("fixed9", 9, 0), ("adaptive9-s8", 0, 8)):
            values, groups = execute_policy(symmetric, weights, bias, policy, {})
            metrics, region = error_record(values, data["reference_fp64"])
            golden = next(c for c in old["cases"] if c["name"] == policy[0])
            assert (
                groups == golden["groups"]
                and metrics == golden["metrics"]
                and array_identity(values) == golden["output_identity"]
            )
            saved[policy[0] + "_region_error_squared"] = region
            cases.append(
                dict(
                    name=policy[0],
                    metrics=metrics,
                    groups=groups,
                    output_identity=array_identity(values),
                    historical_match=True,
                )
            )
        values, groups = affine_policy(coefficient, weights, bias, "zero-point8", {})
        metrics, region = error_record(values, data["reference_fp64"])
        assert (
            groups == z_golden["groups"]
            and metrics == z_golden["metrics"]
            and array_identity(values) == z_golden["output_identity"]
        )
        saved["zero-point8_region_error_squared"] = region
        cases.append(
            dict(
                name="zero-point8",
                metrics=metrics,
                groups=groups,
                output_identity=array_identity(values),
                historical_match=True,
            )
        )
        for threshold, gain in product(THRESHOLDS, GAINS):
            values, groups = execute(
                coefficient, prepared, weights, bias, threshold, gain, saved
            )
            metrics, region = error_record(values, data["reference_fp64"])
            saved[key(threshold, gain) + "_region_error_squared"] = region
            if not any(g["selection"]["refined_rows"] for g in groups):
                assert array_identity(values) == z_golden["output_identity"]
            assert all(
                g["issued_vectors"] == z_golden["groups"][gnum]["matrix_vectors"]
                for gnum, g in enumerate(groups)
            )
            cases.append(
                dict(
                    name=key(threshold, gain),
                    threshold=threshold,
                    gain=gain,
                    metrics=metrics,
                    groups=groups,
                    output_identity=array_identity(values),
                )
            )
        path = output / f"operator{i:03d}.npz"
        np.savez_compressed(path, **saved)
        report["operators"].append(
            dict(
                **identity,
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
                cases=cases,
            )
        )
        if (i + 1) % 12 == 0:
            save_report(output / "report.json", report)
        print(json.dumps(dict(operator=i, complete=True)), flush=True)
    assert len(report["operators"]) == 48
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - start,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
