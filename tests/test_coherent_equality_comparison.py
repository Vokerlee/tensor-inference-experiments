"""Conservation checker rejects hidden policy work and changed layer trajectories."""

from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_coherent_equality import ADDITIONAL, compare_calls


def calls():
    before = [
        dict(
            layer="one",
            input_shape=[1, 1, 4, 4],
            output_shape=[1, 1, 4, 4],
            input_identity="in",
            output_identity="out",
            work=dict(
                issued_vectors=5,
                policy_matrix_products=0,
                coordinate_state_read_bytes=100,
                scalar_scale_multiplies=50,
            ),
        )
    ]
    after = deepcopy(before)
    after[0]["work"].update({key: 0 for key in ADDITIONAL})
    after[0]["work"].update(issued_vectors=4, elided_third_vectors=1)
    return before, after


def test_exact_trajectory_and_return_conservation_accept():
    compare_calls(*calls(), reconstructed=True)


@pytest.mark.parametrize(
    "mutation",
    [
        "policy",
        "state",
        "scales",
        "input",
        "output",
        "missing-layer",
        "missing-field",
        "hidden-field",
        "lost-return",
    ],
)
def test_hidden_work_or_trajectory_change_reject(mutation):
    before, after = calls()
    if mutation == "policy":
        after[0]["work"]["policy_matrix_products"] = 1
    elif mutation == "state":
        after[0]["work"]["coordinate_state_read_bytes"] -= 1
    elif mutation == "scales":
        after[0]["work"]["scalar_scale_multiplies"] -= 1
    elif mutation == "input":
        after[0]["input_identity"] = "other"
    elif mutation == "output":
        after[0]["output_identity"] = "other"
    elif mutation == "missing-layer":
        after = []
    elif mutation == "missing-field":
        after[0]["work"].pop("equality_candidate_rows")
    elif mutation == "hidden-field":
        after[0]["work"]["hidden"] = 1
    else:
        after[0]["work"]["issued_vectors"] -= 1
    with pytest.raises(ValueError):
        compare_calls(before, after, reconstructed=True)
