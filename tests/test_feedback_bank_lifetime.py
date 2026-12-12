"""Finite state ownership, forced tails and unchanged native gate anchors."""

from fractions import Fraction as F
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from feedback_bank_lifetime import explicit_targets, finite_traces, from_norm, query_vertices
from native_scalar_gate import ScalarModel, calibration


def test_current_cohort_does_not_create_new_query_inputs():
    assert query_vertices(1, 64, 4) == 64
    assert query_vertices(2, 2, 2) == 8
    assert query_vertices(3, 2, 2) == 18
    assert query_vertices(4, 1, 2) == 10
    assert len(explicit_targets(3, 2, 2)) == 18
    assert query_vertices(3, 2, 0) == 0


def test_budget_domain_is_not_silently_clipped():
    for args in ((1, 2, 3), (0, 2, 1), (2, 0, 1), (2, 2, -1), (True, 1, 1)):
        with pytest.raises(ValueError):
            query_vertices(*args)


def test_adaptivity_and_hidden_state_mutations_break_naive_accounting():
    assert sum(r['inaccurate_low'] for r in finite_traces(4)) == 8
    assert sum(r['inaccurate_low'] for r in finite_traces(1)) == 1
    assert sum(r['inaccurate_low'] for r in finite_traces(0)) == 0
    assert sum(r['inaccurate_low'] for r in finite_traces(1, hidden_seed=True)) == 8


def test_cached_norm_preserves_native_gate_words():
    observation = np.ones((2, 63), dtype=np.float32) / 32
    table = calibration(63, 6400)
    upper = ScalarModel().norm(observation)[1]
    expected = ScalarModel().gate(observation, 1 / 64, 1 / 16, 10., table, F(1, 20))
    actual = from_norm(upper, 1 / 64, 1 / 16, 10., table, F(1, 20))
    assert actual[0] == expected[0]
    np.testing.assert_array_equal(np.array(actual[1:]).view(np.uint32), np.array(expected[1:]).view(np.uint32))
