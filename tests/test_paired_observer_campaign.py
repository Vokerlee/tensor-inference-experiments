"""Policy evidence must exclude narrow layers and reject altered ledgers."""

import copy
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_observer_policy_audit import audit_policies, match_fields


def policy_evidence():
    baseline = np.array([1.0, 4.0, 9.0])
    candidate = np.array([2.0, 1.0, 5.0])
    operators = [
        {
            "narrow_control": False,
            "baseline_vectors_per_region": 64,
            "candidate_vectors_per_region": 46,
        },
        {
            "narrow_control": True,
            "baseline_vectors_per_region": 36,
            "candidate_vectors_per_region": 46,
        },
    ]
    arrays = {
        "baseline_error_squared": np.tile(baseline, 2),
        "candidate_error_squared": np.tile(candidate, 2),
        "baseline_vectors": np.array([64] * 3 + [36] * 3),
        "candidate_vectors": np.full(6, 46),
        "wide": np.array([True] * 3 + [False] * 3),
    }
    estimates, policies = {}, []
    for rank in (0, 1, 2):
        for format in ("fp64", "fp32", "pot", "dyadic3"):
            for i in range(2):
                estimates[(i, "f2", rank, format)] = np.full(3, 2.0)
                estimates[(i, "sfc46", rank, format)] = np.array([1.0, 3.0, np.nan])
            for index, margin in enumerate((0.75, 0.9, 1, 1.25, 2)):
                mask = np.array([True, margin == 2, False, False, False, False])
                key = f"r{rank}-{format}-margin{index}"
                arrays[key] = mask
                policies.append(
                    {
                        "rank": rank,
                        "format": format,
                        "estimated_ratio_limit": margin,
                        "mask": key,
                        "accepted_regions": 2 if margin == 2 else 1,
                        "actual_sse_increase_regions": 1,
                        "nominal_dense_saved_vectors": 36 if margin == 2 else 18,
                        "nominal_dense_baseline_vectors": 300,
                        "baseline_sample_sse": 28.0,
                        "selected_sample_sse": 26.0 if margin == 2 else 29.0,
                    }
                )
    return (
        {"policies": policies},
        arrays,
        operators,
        estimates,
        [baseline] * 2,
        [candidate] * 2,
    )


def test_policy_counts_include_overhead_free_work_and_actual_error_failures():
    checked = audit_policies(*policy_evidence())
    assert len(checked) == 60
    assert checked[0]["actual_sse_increase_regions"] == 1
    assert checked[0]["selected_sample_sse"] > checked[0]["baseline_sample_sse"]


@pytest.mark.parametrize(
    "field",
    [
        "accepted_regions",
        "actual_sse_increase_regions",
        "nominal_dense_saved_vectors",
        "nominal_dense_baseline_vectors",
        "baseline_sample_sse",
        "selected_sample_sse",
    ],
)
def test_corrupt_policy_evaluation_is_rejected(field):
    args = list(policy_evidence())
    args[0]["policies"][0][field] += 1
    with pytest.raises(ValueError, match="policy evaluation"):
        audit_policies(*args)


@pytest.mark.parametrize("index", [3, 5])
def test_forced_selection_of_narrow_or_nonfinite_region_is_rejected(index):
    args = list(policy_evidence())
    args[1]["r0-fp64-margin0"][index] = True
    with pytest.raises(ValueError, match="policy decisions"):
        audit_policies(*args)


def test_duplicated_policy_or_false_integer_counter_is_rejected():
    args = list(policy_evidence())
    args[0]["policies"].append(copy.deepcopy(args[0]["policies"][0]))
    with pytest.raises(ValueError, match="unique policy"):
        audit_policies(*args)
    with pytest.raises(ValueError):
        match_fields({"count": False}, {"count": 0}, "boolean counter")


def test_auditor_imports_without_loading_torch_or_candidate_implementations():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import paired_observer_policy_audit; "
        "assert not any(k in sys.modules for k in "
        "('torch','paired_error_model','coefficient_codecs','bilinear_observer_inputs','block_scale_formats'))"
    )
    subprocess.run([sys.executable, "-c", code, str(scripts)], check=True)
