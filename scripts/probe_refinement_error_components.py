"""Explain four preselected width-budget regressions using finite references.

Extra matrix products are offline diagnostic oracles, never part of a runtime
precision policy. This is not a new inference-quality or energy experiment.
"""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from error_component_statistics import components
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from probe_activation_high_correction import encoded_weights
from probe_prefix_refinement import SOURCES as OLD_SOURCES, execute
from winograd_error_observer import restore_products, subtile_inputs
from winograd_precision_control import encode


ROOT = Path(__file__).resolve().parents[1]
LAYERS = ("conv_in", "up_blocks.4.0.conv")
SOURCES = tuple(
    dict.fromkeys((Path(__file__).name, "error_component_statistics.py", *OLD_SOURCES))
)


def inverse_with_bias(products, bias):
    result = restore_products(torch.from_numpy(products), 2).numpy()
    if bias is not None:
        result += bias.astype(result.dtype)[None, :, None, None]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads(args.source.read_text())
    audit = json.loads(args.audit.read_text())
    assert parent["status"] == audit["status"] == "complete" and audit[
        "source_report_sha256"
    ] == digest(args.source)

    def ancestor(document, key):
        path = ROOT / document[key]
        assert digest(path) == document[key + "_sha256"]
        return json.loads(path.read_text())

    old = ancestor(parent, "source_report")
    affine = ancestor(old, "affine_report")
    adaptive = ancestor(affine, "adaptive_report")
    producer = ancestor(adaptive, "source_report")
    precision = ancestor(producer, "precision_report")
    workpath = ROOT / precision["source_report"]
    assert digest(workpath) == precision["source_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        audit_report=str(args.audit.resolve().relative_to(ROOT)),
        audit_report_sha256=digest(args.audit),
        selected_layers=list(LAYERS),
        operators=[],
        limitations=[
            "Four cases selected after observing local regressions, not an unseen quality test. No policy is tuned or changed.",
            "Persistent baseline error includes fixed W8 preparation AND original FP32 transform effects relative to the stored spatial FP64 reference. It is not isolated weight error.",
            "Binary64 products/inverse define a finite reference, not exact real arithmetic. Rounding residual includes differences from that declared reference.",
            "Additional products are offline diagnostics, not deployed selector overhead. No new full-network execution, task metric, target timing or energy result.",
        ],
    )
    for i, (identity, data, weight, bias) in enumerate(operators(ROOT, workpath)):
        if identity["layer"] not in LAYERS:
            continue
        previous = parent["operators"][i]
        assert (
            all(previous[k] == v for k, v in identity.items())
            and audit["operators"][i]["passed"]
        )
        historic = next(
            c
            for c in producer["operators"][i]["cases"]
            if c["key"] == "exact-producer-trim"
        )
        weights = encoded_weights(weight, historic["groups"])
        source = subtile_inputs(torch.from_numpy(data["patches"]), 2).numpy()
        prepared = []
        base_acc = None
        for g, (w, step) in enumerate(weights):
            x = source[:, :, 256 * g : 256 * (g + 1)]
            prepared.append((encode(x, 8), encode(x, 9)))
            wq = w.astype(np.float64) * step[:, None, :].astype(np.float64)
            term = x.astype(np.float64) @ wq
            base_acc = term if base_acc is None else base_acc + term
        baseline = inverse_with_bias(base_acc, bias)
        reference = data["reference_fp64"]
        saved = {}
        cases = []
        for policy in [("fixed-s8", None), ("width-ratio16", 16)]:
            name, ratio = policy
            actual, groups = execute(source, weights, bias, prepared, policy, {})
            golden = next(c for c in previous["cases"] if c["name"] == name)
            assert (
                groups == golden["groups"]
                and array_identity(actual) == golden["output_identity"]
            )
            activation_acc = None
            source_sse = 0
            refined_rows = 0
            for g, ((coarse, fine), (w, step)) in enumerate(
                zip(prepared, weights, strict=True)
            ):
                x = source[:, :, 256 * g : 256 * (g + 1)]
                threshold = (
                    8
                    if ratio is None
                    else min(x.shape[-1], ratio * x.shape[-1] // w.shape[-1])
                )
                degree = np.count_nonzero(
                    (fine.codes < -128) | (fine.codes > 127), axis=-1
                )
                chosen = (degree > 0) & (degree <= threshold)
                q = np.where(chosen[..., None], fine.codes, coarse.codes).astype(
                    np.int32
                )
                scale = np.where(chosen, fine.steps, coarse.steps)
                assert (
                    array_identity(q) == golden["groups"][g]["source_codes"]
                    and array_identity(scale) == golden["groups"][g]["source_steps"]
                )
                delta = q.astype(np.float64) * scale[:, :, None] - x.astype(np.float64)
                local = np.square(delta).sum(axis=-1)
                assert float(local.sum()) == golden["groups"][g]["source_error_squared"]
                saved[f"{name}_g{g}_source_error_squared"] = local
                source_sse += float(local.sum())
                refined_rows += int(chosen.sum())
                wq = w.astype(np.float64) * step[:, None, :].astype(np.float64)
                term = delta @ wq
                activation_acc = (
                    term if activation_acc is None else activation_acc + term
                )
            activation = restore_products(torch.from_numpy(activation_acc), 2).numpy()
            statistics = components(reference, baseline, activation, actual)
            saved.update({name + "_" + key: value for key, value in statistics.items()})
            totals = {
                key: float(value.sum())
                for key, value in statistics.items()
                if key != "closure_maximum_absolute"
            }
            totals["closure_maximum_absolute"] = float(
                statistics["closure_maximum_absolute"].max()
            )
            expected = golden["metrics"]["sum_squared_error"]
            np.testing.assert_allclose(
                totals["observed_error_squared"], expected, rtol=2e-14, atol=1e-14
            )
            cases.append(
                dict(
                    name=name,
                    refined_rows=refined_rows,
                    source_error_squared=source_sse,
                    observed_output_identity=array_identity(actual),
                    finite_baseline_identity=array_identity(baseline),
                    finite_activation_identity=array_identity(activation),
                    totals=totals,
                )
            )
        before, after = [case["totals"] for case in cases]
        changes = dict(
            activation_squared=after["activation_squared"]
            - before["activation_squared"],
            persistent_activation_cross=after["persistent_activation_cross"]
            - before["persistent_activation_cross"],
            ideal_error_squared=after["ideal_error_squared"]
            - before["ideal_error_squared"],
            observed_error_squared=after["observed_error_squared"]
            - before["observed_error_squared"],
        )
        changes["arithmetic_change"] = (
            changes["observed_error_squared"] - changes["ideal_error_squared"]
        )
        np.testing.assert_allclose(
            changes["ideal_error_squared"],
            changes["activation_squared"] + changes["persistent_activation_cross"],
            rtol=2e-11,
            atol=1e-10,
        )
        path = output / f"operator{i:03d}.npz"
        np.savez_compressed(path, **saved)
        report["operators"].append(
            dict(
                **identity,
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
                cases=cases,
                changes=changes,
            )
        )
        print(
            json.dumps(
                dict(
                    capture=identity["capture"],
                    layer=identity["layer"],
                    changes=changes,
                )
            ),
            flush=True,
        )
    assert len(report["operators"]) == 4
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - started,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
