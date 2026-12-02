"""Independent evaluation and ledger checks for saved observer decisions."""

import numpy as np

from paired_observer_audit import identical

FORMATS = ("fp64", "fp32", "pot", "dyadic3")
MARGINS = (0.75, 0.9, 1, 1.25, 2)


def match_fields(actual, expected, message):
    if any(
        type(actual.get(key)) is not type(value) or actual[key] != value
        for key, value in expected.items()
    ):
        raise ValueError(message)


def audit_policies(report, arrays, operators, estimates, baselines, candidates):
    baseline = np.concatenate(baselines)
    candidate = np.concatenate(candidates)
    bv = np.concatenate(
        [
            np.full(len(baselines[i]), op["baseline_vectors_per_region"])
            for i, op in enumerate(operators)
        ]
    )
    cv = np.concatenate(
        [
            np.full(len(baselines[i]), op["candidate_vectors_per_region"])
            for i, op in enumerate(operators)
        ]
    )
    wide = np.concatenate(
        [
            np.full(len(baselines[i]), not op["narrow_control"])
            for i, op in enumerate(operators)
        ]
    )
    for key, expected in (
        ("baseline_error_squared", baseline),
        ("candidate_error_squared", candidate),
        ("baseline_vectors", bv),
        ("candidate_vectors", cv),
        ("wide", wide),
    ):
        identical(arrays[key], expected, key)
    unique = {
        (row["rank"], row["format"], row["estimated_ratio_limit"]): row
        for row in report["policies"]
    }
    if len(unique) != 60 or len(report["policies"]) != 60:
        raise ValueError("complete unique policy controls required")
    checked = []
    for rank in (0, 1, 2):
        for format in FORMATS:
            pb = np.concatenate(
                [estimates[(i, "f2", rank, format)] for i in range(len(operators))]
            )
            pc = np.concatenate(
                [estimates[(i, "sfc46", rank, format)] for i in range(len(operators))]
            )
            for index, margin in enumerate(MARGINS):
                take = (
                    wide
                    & (cv < bv)
                    & np.isfinite(pb)
                    & np.isfinite(pc)
                    & (pb >= 0)
                    & (pc >= 0)
                    & (pc <= margin * pb)
                )
                key = f"r{rank}-{format}-margin{index}"
                identical(arrays[key], take, "policy decisions")
                row = unique[(rank, format, margin)]
                expected = {
                    "mask": key,
                    "accepted_regions": int(take.sum()),
                    "actual_sse_increase_regions": int(
                        (take & (candidate > baseline)).sum()
                    ),
                    "nominal_dense_saved_vectors": int(np.sum((bv - cv)[take])),
                    "nominal_dense_baseline_vectors": int(bv.sum()),
                    "baseline_sample_sse": float(baseline.sum()),
                    "selected_sample_sse": float(
                        np.where(take, candidate, baseline).sum()
                    ),
                }
                match_fields(row, expected, "policy evaluation or work differs")
                checked.append(dict(row))
    return checked
