"""Causal hints must ignore current/future thresholds and reset per call."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from replay_spatial_joint_thresholds import causal_counts, query_table


@pytest.mark.parametrize("method", ("last", "median3", "ema-half"))
def test_predictors_are_causal_and_each_call_begins_with_cold_work(method):
    table = query_table()
    original = np.array([-4, -5, -3, 0, 7], np.int16)
    changed = np.array([-4, -5, 16, -32, 16], np.int16)
    cold = np.array([7, 8, 8, 8, 8], np.uint8)
    first_hints, counts = causal_counts(original, cold, table, method)
    changed_hints, _ = causal_counts(changed, cold, table, method)
    np.testing.assert_array_equal(first_hints[:3], changed_hints[:3])
    assert first_hints[0] == -33 and counts[0] == 7
    again, work = causal_counts(original[3:], cold[3:], table, method)
    assert again[0] == -33 and work[0] == 8
    for index in range(1, len(original)):
        assert counts[index] == table[first_hints[index] + 32, original[index] + 32]
