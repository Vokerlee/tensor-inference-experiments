"""Compare a spatial-coset candidate with exactly the old cached weight sample.

Reuse hash-bound old filter positions, complete-group steps and valid fallback
codes. No new activations, calibration, model download or whole-network result.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from constrained_winograd_weights import CompatibleWeights, recover_spatial
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from probe_compatible_winograd_weights import statistics
from spatial_lattice_weights import improve_filters


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "spatial_lattice_weights.py",
            "constrained_winograd_weights.py",
            "probe_compatible_winograd_weights.py",
            "frozen_spatial_inputs.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    parent = json.loads(args.parent.read_text())
    assert parent["status"] == "complete"
    work = ROOT / parent["work_report"]
    assert digest(work) == parent["work_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        parent_report=str(args.parent.resolve().relative_to(ROOT)),
        parent_report_sha256=digest(args.parent),
        parent_pooled=parent["pooled"],
        operators=[],
        limitations=[
            "Offline weight/impulse distortion only; same24576 sampled kernels and complete-group steps, no inference/activation/task result.",
            "D_n parity correction and coset decoding are known methods, not a claimed new nearest-point theorem.",
            "Transformed INT8 box changes the optimization: bounded finite-family plus valid old fallback is not a globally bounded optimum.",
            "Candidate computation is weight preparation, not a lightweight live activation controller.",
            "No target timing, energy, bank throughput or controller advantage is established.",
        ],
    )
    for identity, _, weights, _ in operators(ROOT, work):
        if identity["capture"] != 0:
            break
        old = parent["operators"][len(report["operators"])]
        assert all(old[k] == v for k, v in identity.items())
        assert old["weight_shape"] == list(weights.shape)
        path = ROOT / old["arrays"]
        assert digest(path) == old["arrays_sha256"]
        with np.load(path, allow_pickle=False) as data:
            values = weights[data["output_indices"], data["channel_indices"]].copy()
            steps = data["common8"].copy()
            u = data["compatible8_codes"].copy()
        q = recover_spatial(u).astype(np.int16)
        fallback = CompatibleWeights(u, q, {})
        old_metrics = statistics(values, u, steps[:, None, None])
        assert (
            old_metrics
            == next(c for c in old["cases"] if c["key"] == "compatible8")["metrics"]
        )
        candidate = improve_filters(values, steps, fallback=fallback)
        metrics = statistics(values, candidate.transformed, steps[:, None, None])
        reference = values.astype(np.float64)
        old_error = np.sum(
            (reference - q.astype(np.float64) * steps[:, None, None]) ** 2, axis=(1, 2)
        )
        new_error = np.sum(
            (reference - candidate.spatial.astype(np.float64) * steps[:, None, None])
            ** 2,
            axis=(1, 2),
        )
        assert np.all(new_error <= old_error)
        assert metrics["recovered_kernel_mismatch_sse"] == 0
        assert np.isclose(
            metrics["sum_squared_error"], 4 * new_error.sum(), rtol=2e-15, atol=0
        )
        path = output / f"operator{len(report['operators']):03d}.npz"
        np.savez_compressed(
            path,
            transformed=candidate.transformed,
            spatial=candidate.spatial,
            original_filter_sse=old_error,
            new_filter_sse=new_error,
        )
        report["operators"].append(
            dict(
                **identity,
                weight_shape=list(weights.shape),
                sampled_filters=len(values),
                metrics=metrics,
                preparation=candidate.statistics,
                transformed_identity=array_identity(candidate.transformed),
                spatial_identity=array_identity(candidate.spatial),
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
            )
        )
        save_report(output / "report.json", report)
        print(
            f"layer {len(report['operators'])}: {identity['layer']}, L2={metrics['operator_relative_l2']:.8f}",
            flush=True,
        )
    assert len(report["operators"]) == len(parent["operators"]) == 24
    error = sum(op["metrics"]["sum_squared_error"] for op in report["operators"])
    energy = sum(
        op["metrics"]["reference_squared_energy"] for op in report["operators"]
    )
    report.update(
        status="complete",
        pooled=dict(
            sum_squared_error=error,
            reference_squared_energy=energy,
            operator_relative_l2=float(np.sqrt(error / energy)),
        ),
        preparation_totals={
            key: sum(op["preparation"][key] for op in report["operators"])
            for key in (
                "filters",
                "strictly_improved_filters",
                "kept_fallback_filters",
                "no_valid_bounded_family",
                "unbounded_selected_outside_box",
                "matches_unbounded_sse",
            )
        },
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)
    print(
        json.dumps(
            dict(pooled=report["pooled"], preparation=report["preparation_totals"]),
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
