"""New integer policies must use live saved energies, not error labels."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_routing_value import policies, policy_seed


def test_integer_policy_depends_on_estimates_and_work_scope_not_true_errors():
    parent = dict(
        policies=[dict(mask="old", rank=1, format="pot", estimated_ratio_limit=1)],
        operators=[dict(operator=0), dict(operator=1)],
    )
    data = dict(
        old=np.array([True, False, False, False]),
        wide=np.array([True, True, False, False]),
        baseline_vectors=np.full(4, 64),
        candidate_vectors=np.full(4, 46),
    )
    estimates = {}
    for op in range(2):
        estimates[op, "f2", "ipot8-r12"] = np.ones(2, np.float32)
        estimates[op, "sfc46", "ipot8-r12"] = np.array([0.5, 2], np.float32)
    rows = policies(parent, data, estimates, dict(formats=["ipot8-r12"]))
    assert len(rows) == 6
    assert data["integer-ipot8-r12-margin2"].tolist() == [True, False, False, False]
    # Modifying unknown actual errors cannot affect this function's decision.
    data["candidate_error_squared"] = np.zeros(4)
    data["baseline_error_squared"] = np.full(4, 100)
    policies(parent, data, estimates, dict(formats=["ipot8-r12"]))
    assert data["integer-ipot8-r12-margin2"].tolist() == [True, False, False, False]
    assert rows[-1]["origin"] == "integer-observer"


def test_policy_seed_is_label_bound_and_does_not_depend_on_list_order():
    assert policy_seed(7, "b") == policy_seed(7, "b")
    assert policy_seed(7, "b") != policy_seed(7, "a")
    assert policy_seed(7, "b") != policy_seed(8, "b")
