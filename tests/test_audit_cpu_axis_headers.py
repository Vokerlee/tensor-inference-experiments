from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_cpu_axis_headers import group_check, routing_difference
from array_evidence_audit import array_identity


def record():
    steps = np.ones((16, 2), np.float32)
    return dict(
        source_identity=dict(shape=[16, 2, 3]),
        baseline_steps=steps.tolist(),
        source_active=np.ones((16, 2), bool).tolist(),
        natural_admitted=np.ones((4, 2), bool).tolist(),
        admitted=np.ones((4, 2), bool).tolist(),
        shared_groups=8,
        eligible_groups=8,
        source_steps=array_identity(steps),
        counterfactual_mode_changes=0,
    )


@pytest.mark.parametrize("corrupt", [None, "decision", "steps", "overwrite"])
def test_header_equations_reject_wrong_decision_step_or_counterfactual_count(corrupt):
    item = deepcopy(record())
    if corrupt == "decision":
        item["natural_admitted"][0][0] = False
    elif corrupt == "steps":
        item["source_steps"]["sha256"] = "0" * 64
    elif corrupt == "overwrite":
        item["counterfactual_mode_changes"] = 1
    if corrupt:
        with pytest.raises(ValueError):
            group_check(item, "range2.0", "row")
    else:
        assert group_check(item, "range2.0", "row")["reusable"] == 8


def test_opposing_switches_do_not_disappear_into_the_net_counter():
    a = np.zeros(64, bool)
    b = a.copy()
    b[:21] = True
    a[21:43] = True
    difference = routing_difference({("layer", 0, 0): a}, {("layer", 0, 0): b})
    assert difference["hamming"] == 43
    assert difference["net_shared"] == -1
    assert difference["off_to_on"] == 21 and difference["on_to_off"] == 22
