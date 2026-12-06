from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_range_carry_rows import decision


def observations():
    return dict(
        candidate_degree=np.array([[0, 1, 4, 8, 9, 256]], np.uint16),
        live=np.array([[0, 1, 1, 1, 1, 1]], np.uint8),
        coarse_step=np.array([[1, 2, 2, 1.49, 2, 2]], np.float32),
        fine_step=np.ones((1, 6), np.float32),
        coarse_center=np.array([[0, 128, -127, 3, 7, -4]], np.int16),
        selected_center=np.array([[0, 0, 0, 3, 7, -4]], np.int16),
        selected_degree=np.array([[0, 1, 4, 0, 0, 0]], np.uint8),
    )


def test_independent_gate_keeps_degree_and_scale_gain_constraints():
    active, gate, chosen, steps = decision(observations(), threshold=8, gain=1.5)
    np.testing.assert_array_equal(chosen, [[False, True, True, False, False, False]])
    np.testing.assert_array_equal(steps, np.array([[1, 1, 1, 1.49, 2, 2]], np.float32))
    assert int(active.sum()) == 5 and int(gate.sum()) == 4


@pytest.mark.parametrize(
    "field,index,value",
    (
        ("selected_degree", 3, 8),
        ("selected_degree", 4, 9),
        ("selected_center", 1, 128),
        ("candidate_degree", 5, 300),
    ),
)
def test_wrong_gain_degree_or_offset_decisions_are_rejected(field, index, value):
    rows = observations()
    rows[field][0, index] = value
    with pytest.raises(AssertionError):
        decision(rows, threshold=8, gain=1.5)
