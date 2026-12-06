"""Independently replay four frozen error decompositions, without the new helper.

Historical source grids, W8 preparation, input loader and inverse transform are
shared and hash-bound. Integer products, selected grids and component reductions
are reconstructed here; no causal encoder or diagnostic executor is imported.
"""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from probe_activation_high_correction import encoded_weights
from winograd_error_observer import restore_products, subtile_inputs
from winograd_precision_control import encode


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "array_evidence_audit.py",
    "experiment_evidence.py",
    "frozen_spatial_inputs.py",
    "probe_activation_high_correction.py",
    "winograd_error_observer.py",
    "winograd_reference.py",
    "winograd_precision_control.py",
)


def terms(reference, baseline, activation, actual):
    """Use independent per-region dot reductions, including signed cross terms."""
    result = {}
    for r in range(len(reference)):
        ref = reference[r].astype(np.float64).ravel()
        base = baseline[r].ravel()
        act = activation[r].ravel()
        output = actual[r].astype(np.float64).ravel()
        persistent = base - ref
        rounding = output - (base + act)
        residual = output - ref
        ideal = base + act - ref
        row = dict(
            persistent_squared=np.dot(persistent, persistent),
            activation_squared=np.dot(act, act),
            rounding_squared=np.dot(rounding, rounding),
            persistent_activation_cross=2 * np.dot(persistent, act),
            persistent_rounding_cross=2 * np.dot(persistent, rounding),
            activation_rounding_cross=2 * np.dot(act, rounding),
            ideal_error_squared=np.dot(ideal, ideal),
            observed_error_squared=np.dot(residual, residual),
            reference_squared=np.dot(ref, ref),
            closure_maximum_absolute=np.max(
                np.abs(residual - persistent - act - rounding)
            ),
        )
        for key, value in row.items():
            result.setdefault(key, []).append(value)
    return {key: np.asarray(value) for key, value in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)

    def parent(document, key):
        path = ROOT / document[key]
        assert digest(path) == document[key + "_sha256"]
        return json.loads(path.read_text())

    native = json.loads(args.source.read_text())
    assert native["status"] == "complete"
    prefix = parent(native, "source_report")
    previous_audit = parent(native, "audit_report")
    assert previous_audit["source_report_sha256"] == digest(
        ROOT / native["source_report"]
    )
    old = parent(prefix, "source_report")
    affine = parent(old, "affine_report")
    adaptive = parent(affine, "adaptive_report")
    producer = parent(adaptive, "source_report")
    precision = parent(producer, "precision_report")
    workpath = ROOT / precision["source_report"]
    assert digest(workpath) == precision["source_report_sha256"]
    selected = {(op["capture"], op["layer"]): op for op in native["operators"]}
    assert len(selected) == 4
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        operators=[],
        limitations=[
            "Historical grids, W8, source loader and inverse remain shared. New diagnostic helper, executor and causal prefix encoder are not imported.",
            "Checks a finite-reference decomposition of four development regressions, not unseen task quality, hardware timing or energy.",
        ],
    )
    for i, (identity, data, weight, bias) in enumerate(operators(ROOT, workpath)):
        key = identity["capture"], identity["layer"]
        if key not in selected:
            continue
        record = selected[key]
        assert all(record[k] == v for k, v in identity.items())
        source = subtile_inputs(torch.from_numpy(data["patches"]), 2).numpy()
        reference = data["reference_fp64"]
        history = next(
            c
            for c in producer["operators"][i]["cases"]
            if c["key"] == "exact-producer-trim"
        )
        weights = encoded_weights(weight, history["groups"])
        base_acc = None
        for g, (w, scale) in enumerate(weights):
            x = source[:, :, g * 256 : (g + 1) * 256].astype(np.float64)
            wq = w.astype(np.float64) * scale[:, None, :].astype(np.float64)
            part = x @ wq
            base_acc = part if base_acc is None else base_acc + part
        baseline = restore_products(torch.from_numpy(base_acc), 2).numpy()
        if bias is not None:
            baseline += bias.astype(np.float64)[None, :, None, None]
        attachment = ROOT / record["arrays"]
        assert digest(attachment) == record["arrays_sha256"]
        checked = []
        with np.load(attachment, allow_pickle=False) as saved:
            for case in record["cases"]:
                name = case["name"]
                oldcase = next(
                    c for c in prefix["operators"][i]["cases"] if c["name"] == name
                )
                actual_acc = activation_acc = direct_acc = None
                source_values = integer_values = 0
                for g, (w, scale) in enumerate(weights):
                    x = source[:, :, g * 256 : (g + 1) * 256]
                    coarse, fine = encode(x, 8), encode(x, 9)
                    limit = (
                        8
                        if name == "fixed-s8"
                        else min(x.shape[-1], 16 * x.shape[-1] // w.shape[-1])
                    )
                    count = ((fine.codes < -128) | (fine.codes > 127)).sum(axis=-1)
                    chosen = (count != 0) & (count <= limit)
                    q = np.where(chosen[..., None], fine.codes, coarse.codes).astype(
                        np.int32
                    )
                    step = np.where(chosen, fine.steps, coarse.steps)
                    group = oldcase["groups"][g]
                    assert array_identity(q) == group["source_codes"]
                    assert array_identity(step) == group["source_steps"]
                    quantized = q.astype(np.float64) * step[..., None]
                    delta = quantized - x.astype(np.float64)
                    np.testing.assert_array_equal(
                        np.square(delta).sum(axis=-1),
                        saved[f"{name}_g{g}_source_error_squared"],
                    )
                    wq = w.astype(np.float64) * scale[:, None, :].astype(np.float64)
                    activation_part = delta @ wq
                    direct_part = quantized @ wq
                    integer = (q.astype(np.float64) @ w.astype(np.float64)).astype(
                        np.int32
                    )
                    assert array_identity(integer) == group["integer_output_identity"]
                    part = (integer.astype(np.float32) * step[..., None]) * scale[
                        :, None, :
                    ]
                    actual_acc = part if actual_acc is None else actual_acc + part
                    activation_acc = (
                        activation_part
                        if activation_acc is None
                        else activation_acc + activation_part
                    )
                    direct_acc = (
                        direct_part if direct_acc is None else direct_acc + direct_part
                    )
                    source_values += q.size
                    integer_values += integer.size
                actual = restore_products(torch.from_numpy(actual_acc), 2).numpy()
                activation = restore_products(
                    torch.from_numpy(activation_acc), 2
                ).numpy()
                direct = restore_products(torch.from_numpy(direct_acc), 2).numpy()
                if bias is not None:
                    actual += bias[None, :, None, None]
                    direct += bias.astype(np.float64)[None, :, None, None]
                assert (
                    array_identity(actual)
                    == case["observed_output_identity"]
                    == oldcase["output_identity"]
                )
                assert array_identity(baseline) == case["finite_baseline_identity"]
                assert array_identity(activation) == case["finite_activation_identity"]
                direct_difference = float(
                    np.max(np.abs(direct - (baseline + activation)))
                )
                np.testing.assert_allclose(
                    direct, baseline + activation, rtol=2e-12, atol=2e-11
                )
                independent = terms(reference, baseline, activation, actual)
                for field, value in independent.items():
                    np.testing.assert_allclose(
                        value, saved[f"{name}_{field}"], rtol=2e-12, atol=2e-12
                    )
                    total = float(
                        value.max()
                        if field == "closure_maximum_absolute"
                        else value.sum()
                    )
                    np.testing.assert_allclose(
                        total, case["totals"][field], rtol=2e-12, atol=2e-12
                    )
                checked.append(
                    dict(
                        name=name,
                        source_values_checked=source_values,
                        integer_values_checked=integer_values,
                        final_values_checked=actual.size,
                        direct_affine_maximum_absolute=direct_difference,
                        component_regions_checked=len(reference),
                        passed=True,
                    )
                )
        report["operators"].append(dict(**identity, cases=checked, passed=True))
        print(json.dumps(dict(**identity, passed=True)), flush=True)
    assert len(report["operators"]) == len(selected)
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - started,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
