"""Reject lost matrix work, altered trajectories and self-consistent free queues."""

from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_joint_cohort_execution import compare_calls
from audit_joint_column_storage import check
from joint_column_storage import JointColumnContract


@pytest.mark.parametrize(
    "mutation", ["output", "returns", "scale-work", "extra-policy-matmul"]
)
def test_cohort_changes_cannot_hide_arithmetic_or_layer_changes(mutation):
    before = [
        dict(
            layer="one",
            input_shape=[1, 3, 4, 4],
            output_shape=[1, 5, 4, 4],
            input_identity="a",
            output_identity="b",
            work=dict(
                issued_vectors=46,
                fixed_return_vectors=46,
                scalar_scale_multiplies=72,
                policy_matrix_products=0,
                weight_contexts=46,
            ),
        )
    ]
    changed = deepcopy(before)
    changed[0]["work"]["weight_contexts"] = 23
    compare_calls(before, changed)
    if mutation == "output":
        changed[0]["output_identity"] = "c"
    else:
        field = {
            "returns": "fixed_return_vectors",
            "scale-work": "scalar_scale_multiplies",
            "extra-policy-matmul": "policy_matrix_products",
        }[mutation]
        changed[0]["work"][field] += 1
    with pytest.raises(ValueError):
        compare_calls(before, changed)


def test_declared_zero_queue_does_not_become_a_valid_memory_saving():
    plan = JointColumnContract().plan(channels=32, outputs=7, regions=1)
    plan["settings"]["memory"]["queue_vectors"] = 0
    with pytest.raises(ValueError):
        check(plan)
