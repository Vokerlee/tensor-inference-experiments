"""Reject damaged evidence and keep oracle opportunity conditional on quality."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from winograd_selection_audit import audit_operator, oracle_switch


def evidence():
    rng = np.random.default_rng(60706)
    reference = rng.normal(size=(2, 1, 4, 4))
    projection = rng.normal(size=(1, 4, 4, 2))
    arrays = {
        "patches": rng.normal(size=(2, 1, 6, 6)),
        "selected_indices": np.array([0, 3]),
        "reference_fp64": reference,
        "projection": projection,
    }
    operator = {
        "layer": "fixture",
        "patch_shape": [2, 1, 6, 6],
        "output_shape": [1, 1, 8, 8],
        "shape_only_bf16_f4_preferred_to_int8_f2": True,
        "f2_bf16_work": {
            "K": 128,
            "N": 128,
            "bf16_partial_vectors": 128,
            "bf16_weight_payload_bytes": 4096,
        },
        "f4_bf16_work": {
            "K": 128,
            "N": 128,
            "bf16_partial_vectors": 72,
            "bf16_weight_payload_bytes": 9216,
        },
    }
    rows = []
    for candidate in (
        "f2-bf16",
        "f4-bf16",
        "f2-pot",
        "f2-linear",
        "f4-pot",
        "f4-linear",
    ):
        output = reference + rng.normal(size=reference.shape)
        difference = (output - reference).reshape(2, -1)
        error = (difference**2).sum(-1)
        arrays[candidate + "-output"] = output
        arrays[candidate + "-error_squared"] = error
        if candidate.endswith("bf16"):
            continue
        projected = difference @ projection.reshape(16, 2)
        arrays[candidate + "-projected_error"] = projected
        f2 = candidate.startswith("f2")
        features, planes = (100, 16) if f2 else (72, 36)
        for dtype, size in (("fp64", 8), ("fp32", 4), ("bf16", 2)):
            arrays[f"{candidate}-{dtype}-observation"] = projected.copy()
            for patch in range(2):
                rows.append(
                    {
                        "operator": 0,
                        "layer": "fixture",
                        "patch": patch,
                        "candidate": candidate,
                        "coefficient_dtype": dtype,
                        "rank": 2,
                        "output_error_squared": error[patch],
                        "reference_squared_norm": (reference[patch] ** 2).sum(),
                        "estimated_error_squared": (projected[patch] ** 2).sum() / 2,
                        "observation_arithmetic_error_squared": 0,
                        "integer_partial_vectors_per_region": 64 if f2 else 36,
                        "observer_multiplications_per_region": features * 2,
                        "observer_additions_per_region": (features - 1) * 2,
                        "observer_coefficient_bytes": features * 2 * size,
                        "candidate_weight_code_bytes": planes * 256,
                        "candidate_weight_scale_bytes": planes * 4,
                    }
                )
    return arrays, operator, rows


def test_complete_evidence_and_oracle_respect_stronger_bf16_control():
    arrays, operator, rows = evidence()
    assert len(audit_operator(arrays, operator, rows, 0, [2])) == 6
    result = oracle_switch(
        np.array([1.0, 1.0, 1.0]),
        np.array([0.5, 2.0, 0.1]),
        np.array([64, 64, 36]),
        np.array([36, 36, 36]),
        1,
    )
    assert result["accepted_regions"] == 1
    assert result["saved_vectors"] == 28
    assert result["selected_sample_sse"] == 2.5


@pytest.mark.parametrize(
    "damage", ["error", "projection", "work", "metadata", "duplicate", "bf16"]
)
def test_damaged_metrics_projections_or_physical_counts_are_rejected(damage):
    arrays, operator, rows = deepcopy(evidence())
    if damage == "error":
        arrays["f2-pot-error_squared"][0] += 1
    elif damage == "projection":
        arrays["f4-linear-projected_error"][0, 0] += 1
    elif damage == "work":
        rows[0]["observer_multiplications_per_region"] = 0
    elif damage == "metadata":
        rows[0]["observer_coefficient_bytes"] = 0
    elif damage == "duplicate":
        rows[-1] = rows[0]
    else:
        operator["f4_bf16_work"]["bf16_partial_vectors"] = 1
    with pytest.raises((ValueError, AssertionError)):
        audit_operator(arrays, operator, rows, 0, [2])
