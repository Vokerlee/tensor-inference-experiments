"""Completion-time witness for the independent source decision auditor."""

import numpy as np
import pytest
from audit_service_refinement_rows import decisions
from refinement_admission import Configuration, admit


@pytest.mark.parametrize("step", (4, 8, 16))
@pytest.mark.parametrize("capacity", (8, 32))
def test_completion_times_match_fifo_admission_on_bursts(step, capacity):
    d = np.array([8] * 20 + [1] * 15 + [255] * 4 + [0] * 30 + [3] * 20, np.uint16)
    expected, debt = decisions(d, step, capacity)
    actual, actual_debt, _ = admit(
        d, np.ones(len(d), bool), Configuration(step, capacity)
    )
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_debt, debt)
    assert debt.max() <= step * capacity
    assert not expected[35:39].any()
