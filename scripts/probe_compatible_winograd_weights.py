"""Screen compatible filter rounding on deterministic cached-weight samples.

This measures offline weight/operator distortion, not live inference quality,
hardware cycles or energy. Scales cover entire O/K256 groups; only individual
filters used for distortion measurement are sampled. No activation calibration.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from constrained_winograd_weights import G, L, containing_steps, round_filters
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators


ROOT = Path(__file__).resolve().parents[1]
B = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]])
A = np.array([[1, 1, 1, 0], [0, 1, -1, -1]])
SOURCES = (
    "constrained_winograd_weights.py",
    "frozen_spatial_inputs.py",
    "experiment_evidence.py",
    "array_evidence_audit.py",
)


def group_steps(weights):
    outputs, channels = weights.shape[:2]
    groups = (channels + 255) // 256
    spatial = np.zeros((outputs, groups), np.float64)
    transformed = np.zeros((outputs, groups, 4, 4), np.float64)
    for start in range(0, outputs, 32):
        for k, channel in enumerate(range(0, channels, 256)):
            block = weights[start : start + 32, channel : channel + 256].astype(
                np.float64
            )
            spatial[start : start + 32, k] = np.abs(block).max((1, 2, 3))
            transformed[start : start + 32, k] = np.abs(G @ block @ G.T).max(1)
    return dict(
        spatial8=containing_steps(spatial),
        spatial14=containing_steps(spatial, 14),
        common8=containing_steps(transformed.max((2, 3))),
        coordinate8=containing_steps(transformed),
    )


def direct_operator(weights):
    result = np.zeros((len(weights), 2, 2, 4, 4), np.float64)
    for p in range(2):
        for q in range(2):
            result[:, p, q, p : p + 3, q : q + 3] = weights
    return result


def transformed_operator(weights):
    return np.einsum("pi,qj,nij,ir,js->npqrs", A, A, weights, B, B, optimize=True)


def methods(weights, scales):
    real = weights.astype(np.float64)
    transformed = G @ real @ G.T
    common = scales["common8"]
    rounded = round_filters(weights, common)
    for key in ("spatial8", "spatial14"):
        step = scales[key]
        q = np.rint(real / step[:, None, None]).astype(np.int16)
        u4 = (4 * (G @ q @ G.T)).astype(np.int16)
        yield key, u4, step[:, None, None] / 4, {}
    for key in ("common8", "coordinate8"):
        step = scales[key]
        if step.ndim == 1:
            step = step[:, None, None]
        codes = np.rint(transformed / step).astype(np.int16)
        yield key + "-independent", codes, step, {}
    yield "compatible8", rounded.transformed, common[:, None, None], rounded.statistics


def statistics(original, codes, steps):
    actual = codes.astype(np.float64) * steps
    op = transformed_operator(actual)
    reference = direct_operator(original)
    reconstructed = L @ actual @ L.T
    mismatch = op - direct_operator(reconstructed)
    error = op - reference
    return dict(
        sum_squared_error=float(np.sum(error**2)),
        reference_squared_energy=float(np.sum(reference**2)),
        operator_relative_l2=float(np.linalg.norm(error) / np.linalg.norm(reference)),
        recovered_kernel_mismatch_sse=float(np.sum(mismatch**2)),
        recovered_kernel_mismatch_maximum=float(np.max(np.abs(mismatch))),
        incompatible_filters=int(np.any(mismatch != 0, axis=(1, 2, 3, 4)).sum()),
        maximum_transformed_code=int(np.max(np.abs(codes))),
        transformed_code_histogram={
            str(int(k)): int(v) for k, v in zip(*np.unique(codes, return_counts=True))
        },
        output_coefficients=int(op.size),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--filters", type=int, default=1024)
    args = parser.parse_args()
    if not 1 <= args.filters <= 8192:
        parser.error("--filters must be in 1..8192")
    provenance = source_provenance(ROOT, (Path(__file__).name, *SOURCES))
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        work_report=str(args.work.resolve().relative_to(ROOT)),
        work_report_sha256=digest(args.work),
        sampling=dict(
            seed=1764,
            maximum_filters_per_layer=args.filters,
            rule="without replacement over flattened O,C; sorted; first capture only",
        ),
        operators=[],
        limitations=[
            "Offline weight-only screen; no activation, complete-network or task-quality result.",
            "Common and coordinate scales cover all weights in O/K256 groups, not only sampled filters.",
            "Compatibility refers to ideal exact integer arithmetic with common scales; hardware support is not demonstrated.",
            "Controlled matrix rounding and cross-domain weight compatibility are known prior-art topics.",
            "Independent-coordinate controls can leave the 3x3 filter image; operator error includes all sixteen input impulses.",
            "No measured target energy, bandwidth or cycles; coefficients are not physical matrix-vector issues.",
        ],
    )
    rng = np.random.default_rng(1764)
    for identity, _, weights, _ in operators(ROOT, args.work):
        if identity["capture"] != 0:
            break
        count = weights.shape[0] * weights.shape[1]
        indices = np.sort(rng.choice(count, min(args.filters, count), replace=False))
        o, c = np.unravel_index(indices, weights.shape[:2])
        values = weights[o, c].copy()
        all_scales = group_steps(weights)
        scales = {key: value[o, c // 256] for key, value in all_scales.items()}
        arrays = dict(output_indices=o, channel_indices=c, **scales)
        cases = []
        for key, codes, steps, details in methods(values, scales):
            arrays[key + "_codes"] = codes
            arrays[key + "_steps"] = steps
            cases.append(
                dict(
                    key=key,
                    metrics=statistics(values, codes, steps),
                    preparation=details,
                    code_identity=array_identity(codes),
                )
            )
        path = output / f"operator{len(report['operators']):03d}.npz"
        np.savez_compressed(path, **arrays)
        report["operators"].append(
            dict(
                **identity,
                weight_shape=list(weights.shape),
                sampled_filters=len(indices),
                complete_group_scale_identities={
                    key: array_identity(value) for key, value in all_scales.items()
                },
                cases=cases,
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
            )
        )
        save_report(output / "report.json", report)
        print(
            f"operator {len(report['operators'])}: {identity['layer']}, filters={len(indices)}",
            flush=True,
        )
    assert len(report["operators"]) == 24
    pooled = {}
    for key in [case["key"] for case in report["operators"][0]["cases"]]:
        rows = [
            next(c for c in op["cases"] if c["key"] == key)["metrics"]
            for op in report["operators"]
        ]
        error = sum(row["sum_squared_error"] for row in rows)
        energy = sum(row["reference_squared_energy"] for row in rows)
        pooled[key] = dict(
            sum_squared_error=error,
            reference_squared_energy=energy,
            operator_relative_l2=float(np.sqrt(error / energy)),
            recovered_kernel_mismatch_sse=sum(
                r["recovered_kernel_mismatch_sse"] for r in rows
            ),
            incompatible_filters=sum(r["incompatible_filters"] for r in rows),
        )
    report.update(
        status="complete",
        pooled=pooled,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)
    print(json.dumps(pooled, indent=2), flush=True)


if __name__ == "__main__":
    main()
