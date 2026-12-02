"""Independent checks and opportunity bounds for common-output probe evidence.

NumPy reads saved outputs and observations; it does not import candidate or
observer implementations. These checks do not independently reexecute their
products or regenerate prepared coefficients. An oracle decision sees actual
errors and is an optimistic diagnostic, never a deployable controller.
"""

from math import ceil

import numpy as np


INTEGER_CANDIDATES = ("f2-pot", "f2-linear", "f4-pot", "f4-linear")
CONTROLS = ("f2-bf16", "f4-bf16")
DTYPE_BYTES = {"fp64": 8, "fp32": 4, "bf16": 2}


def same(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError("finite evidence of the declared geometry required")
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=1e-14)


def norm_squared(values):
    return np.square(np.asarray(values, dtype=np.float64)).sum(axis=-1)


def audit_operator(arrays, operator, rows, number, ranks):
    """Recompute every saved SSE, projection, estimate and work/storage field."""
    patches = arrays["patches"]
    reference = arrays["reference_fp64"]
    projection = arrays["projection"]
    count, channels = patches.shape[:2]
    outputs = operator["output_shape"][1]
    if (
        list(patches.shape) != operator["patch_shape"]
        or patches.shape[2:] != (6, 6)
        or reference.shape != (count, outputs, 4, 4)
        or projection.shape != (outputs, 4, 4, max(ranks))
        or arrays["selected_indices"].shape != (count,)
    ):
        raise ValueError("shared source/output region changed")
    for values in (patches, reference, projection):
        if not np.isfinite(values).all():
            raise ValueError("nonfinite probe operands")
    unique = {
        (row["candidate"], row["coefficient_dtype"], row["rank"], row["patch"]): row
        for row in rows
    }
    if len(unique) != len(rows) or len(rows) != 4 * 3 * len(ranks) * count:
        raise ValueError("complete unique candidate/rank/dtype/patch rows required")
    errors = {}
    reference_norms = norm_squared(reference.reshape(count, -1))
    for candidate in (*CONTROLS, *INTEGER_CANDIDATES):
        value = arrays[candidate + "-output"]
        if value.shape != reference.shape or not np.isfinite(value).all():
            raise ValueError("finite complete candidate outputs required")
        difference = (value.astype(np.float64) - reference).reshape(count, -1)
        errors[candidate] = norm_squared(difference)
        same(arrays[candidate + "-error_squared"], errors[candidate])
        tile = int(candidate[1])
        planes, regions = (16, 4) if tile == 2 else (36, 1)
        if candidate in CONTROLS:
            work = operator[f"f{tile}_bf16_work"]
            expected = {
                "K": 128,
                "N": 128,
                "bf16_partial_vectors": planes
                * regions
                * count
                * ceil(channels / 128)
                * ceil(outputs / 128),
                "bf16_weight_payload_bytes": planes
                * ceil(channels / 128)
                * 128
                * outputs
                * 2,
            }
            if any(work[key] != value for key, value in expected.items()):
                raise ValueError("BF16 control work or coefficient capacity changed")
            continue
        projected = difference @ projection.reshape(-1, max(ranks))
        same(arrays[candidate + "-projected_error"], projected)
        for dtype, itemsize in DTYPE_BYTES.items():
            observed = arrays[f"{candidate}-{dtype}-observation"]
            if observed.shape != projected.shape or not np.isfinite(observed).all():
                raise ValueError("finite complete observations required")
            for rank in ranks:
                estimate = norm_squared(observed[:, :rank]) / rank
                # The saved projection was checked against an independent
                # product above. Use its recorded reduction order here: a tiny
                # observer-minus-projection residual magnifies BLAS rounding.
                discrepancy = norm_squared(
                    observed[:, :rank]
                    - arrays[candidate + "-projected_error"][:, :rank]
                )
                features = (planes * regions + 36) * channels
                expected_counts = {
                    "integer_partial_vectors_per_region": planes
                    * regions
                    * ceil(channels / 256)
                    * ceil(outputs / 128),
                    "observer_multiplications_per_region": features * rank,
                    "observer_additions_per_region": (features - 1) * rank,
                    "observer_coefficient_bytes": features * rank * itemsize,
                    "candidate_weight_code_bytes": planes
                    * ceil(channels / 256)
                    * 256
                    * outputs,
                    "candidate_weight_scale_bytes": planes
                    * ceil(channels / 256)
                    * outputs
                    * 4,
                }
                for patch in range(count):
                    row = unique[(candidate, dtype, rank, patch)]
                    if (
                        row["operator"] != number
                        or row["layer"] != operator["layer"]
                        or any(
                            row[key] != value for key, value in expected_counts.items()
                        )
                    ):
                        raise ValueError("operator, vector or observer work changed")
                    for field, value in (
                        ("output_error_squared", errors[candidate][patch]),
                        ("reference_squared_norm", reference_norms[patch]),
                        ("estimated_error_squared", estimate[patch]),
                        ("observation_arithmetic_error_squared", discrepancy[patch]),
                    ):
                        same(row[field], value)
    narrow = 36 * ceil(channels / 128) <= 64 * ceil(channels / 256)
    if operator["shape_only_bf16_f4_preferred_to_int8_f2"] != narrow:
        raise ValueError("strong shape-only control changed")
    return errors


def oracle_switch(baseline, candidate, baseline_vectors, candidate_vectors, multiplier):
    """Per-region actual-SSE constraint; excludes all decision overhead.

    multiplier=1 requires no increase on any accepted region. Values above one
    explicitly relax that local criterion. Sums across layers are diagnostic;
    they are not final-network or generative-quality bounds.
    """
    b, c = np.broadcast_arrays(
        np.asarray(baseline, dtype=np.float64),
        np.asarray(candidate, dtype=np.float64),
    )
    bv, cv = np.broadcast_arrays(baseline_vectors, candidate_vectors)
    if (
        b.shape != bv.shape
        or b.size == 0
        or not np.isfinite(b).all()
        or not np.isfinite(c).all()
        or np.any(b < 0)
        or np.any(c < 0)
        or not np.isfinite(bv).all()
        or not np.isfinite(cv).all()
        or np.any(bv <= 0)
        or np.any(cv <= 0)
        or not np.isfinite(multiplier)
        or multiplier < 1
    ):
        raise ValueError(
            "finite nonnegative errors and positive matching work required"
        )
    take = (cv < bv) & (c <= multiplier * b)
    return {
        "actual_sse_multiplier_limit": multiplier,
        "regions": b.size,
        "accepted_regions": int(take.sum()),
        "baseline_vectors": int(bv.sum()),
        "selected_vectors": int(np.where(take, cv, bv).sum()),
        "saved_vectors": int(np.where(take, bv - cv, 0).sum()),
        "baseline_sample_sse": float(b.sum()),
        "selected_sample_sse": float(np.where(take, c, b).sum()),
        "decision_cost_included": False,
    }
