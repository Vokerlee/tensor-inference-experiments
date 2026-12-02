"""Reject counter corruption independently of the affine execution code."""

from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_decoder_audit import audit_affine_counts


def fixture():
    policy = {
        "force_direct": False,
        "affine_setup_budget_vectors": 0,
        "affine_vector_update_cost": 0.0,
        "affine_epilogue": "int32",
    }
    row = {
        "temporal_algorithm": "affine",
        "K": 256,
        "N": 128,
        "input_shape": [1, 16, 2, 1, 1],
        "output_shape": [1, 129, 2, 1, 1],
        "source_plan_row_k_groups": 1,
        "fast_rows_k_n_groups": 1,
        "affine_selected_rows": 1,
        "ordinary_four_selected_rows": 0,
        "integer_partial_vectors": 10,
        "strong_union_partial_vectors": 11,
        "direct_reuse_partial_vectors": 12,
        "affine_correction_vector_updates": 2,
        "affine_weight_correction_vector_updates": 2,
        "affine_saved_vectors_before_cost": 1,
        "affine_setup_rejected_k_groups": 0,
        "affine_net_saved_vector_equivalents": 1.0,
        "affine_setup_budget_vectors": 0,
        "affine_vector_update_cost": 0.0,
        "integer_epilogue_rows": 1,
        "integer_core_conversion_values": 4,
        "integer_output_conversion_values": 2,
    }
    return row, policy


def test_valid_partial_n_conversion_counts():
    row, policy = fixture()
    audit_affine_counts(row, policy)


@pytest.mark.parametrize(
    "key,value",
    [
        ("integer_partial_vectors", 12),
        ("strong_union_partial_vectors", 13),
        ("affine_correction_vector_updates", 5),
        ("affine_weight_correction_vector_updates", 5),
        ("affine_selected_rows", 2),
        ("source_plan_row_k_groups", 2),
        ("integer_core_conversion_values", 0),
        ("integer_output_conversion_values", 3),
        ("integer_epilogue_rows", 0),
        ("affine_net_saved_vector_equivalents", 2.0),
        ("direct_reuse_partial_vectors", True),
        ("affine_vector_update_cost", 0.25),
    ],
)
def test_corrupt_work_state_or_conversion_rejected(key, value):
    row, policy = fixture()
    row[key] = value
    with pytest.raises(ValueError):
        audit_affine_counts(row, policy)


def test_forced_direct_cannot_claim_fast_path():
    row, policy = fixture()
    policy["force_direct"] = True
    with pytest.raises(ValueError):
        audit_affine_counts(row, policy)


def test_fp32_mode_does_not_claim_integer_conversions():
    row, policy = fixture()
    policy["affine_epilogue"] = "fp32"
    with pytest.raises(ValueError):
        audit_affine_counts(row, policy)
    for key in (
        "integer_epilogue_rows",
        "integer_core_conversion_values",
        "integer_output_conversion_values",
    ):
        row.pop(key)
    audit_affine_counts(row, policy)
