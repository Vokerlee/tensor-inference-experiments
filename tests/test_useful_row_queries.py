from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from useful_row_queries import caps, operator_bound, paid_costs, prefixes, resource_plan


def test_integer_metadata_operator_bound_is_exact_and_handles_short_group():
    assert operator_bound(257, [-2, -1], 10) == Fraction(10, 2) * (256 * Fraction(127, 4) + Fraction(127, 2))
    with pytest.raises(ValueError):
        operator_bound(257, [-2], 10)


def test_nonzero_reference_is_required_even_for_zero_error():
    out = prefixes(np.zeros((1, 3)), np.zeros(3), np.zeros((1, 6, 3)), np.ones(3))
    assert not out['accepted_by_prefix'].any()


def test_queried_completion_certificate_and_monotone_slack():
    e = np.array([[.001, .002, .003]])
    y = np.array([4., 1., 3.]); u = np.broadcast_to(e[:, None] * 2, (1, 6, 3)).copy()
    out = prefixes(e, y, u, np.array([1., 9., 2.]))
    np.testing.assert_array_equal(out['orders'][0, 0, 1, 0], [1, 2, 0])
    for b, eps in enumerate((.005, .01, .02, .05)):
        slack = eps ** 2 * out['lower_by_prefix'][..., b, :] - out['upper_by_prefix'][..., b, :]
        assert np.all(np.diff(slack, axis=-1) >= -1e-14)
    assert np.all(out['upper_by_prefix'][..., -1] == e.sum())


def test_query_gain_oracle_minimizes_cardinality_by_exhaustive_subsets():
    from itertools import combinations
    e = np.array([[.0002, .0003, .0001, .0004]])
    y = np.array([.1, 2., .2, 1.]); u = np.broadcast_to(e[:, None] * 2, (1, 6, 4)).copy()
    out = prefixes(e, y, u, y)
    for size in range(5):
        feasible = any(y[list(s)].sum() > 0 and
            e[0, list(s)].sum() + sum(u[0, 0, j] for j in range(4) if j not in s) <= .05 ** 2 * y[list(s)].sum()
            for s in combinations(range(4), size))
        assert bool(out['accepted_by_prefix'][0, 0, 2, 3, 0, size]) == feasible


def test_fixed_query_reuse_and_weight_programming_are_both_paid():
    p = resource_plan([16, 2880, 1152], 1024)
    assert p['queries'] == [1, 2, 4, 7]
    decisions = np.array([[True, True, False, False]])
    c = paid_costs(p, decisions)
    assert c['issue_cost'][0, 1] == pytest.approx(12 / 23 + 2 / 16)
    assert c['issue_cost'][0, 2] == pytest.approx(1 + 12 / 23 * 4 / 16)
    np.testing.assert_array_equal(c['extra_pe_program_bytes'][0, 0], [207360., 311040.])
    assert c['capacity_legal'].all() and c['source_quantization_elements'] == 16 * 2880


def test_no_full_call_weight_amortization_is_invented_for_unknown_scope():
    p = resource_plan([128, 768, 192], None)
    assert p['queries'] == [1, 16, 32, 63] and p['groups'] == 1
    c = paid_costs(p, np.zeros(4, dtype=bool))
    assert np.all(c['extra_pe_program_bytes'] == 589824.)
    assert not p['original_scope_verified']


def test_equal_gain_oracle_prefers_positive_reference_over_zero_denominator():
    e = np.zeros((1, 2)); y = np.array([0., 1.])
    u = np.broadcast_to(np.array([[[.05 ** 2, 0.]]]), (1, 6, 2)).copy()
    out = prefixes(e, y, u, np.ones(2))
    assert out['orders'][0, 0, 2, 3].tolist() == [1, 0]
    assert out['accepted_by_prefix'][0, 0, 2, 3, 0, 1]
    assert not out['accepted_by_prefix'][0, 0, 0, 3, 0, 1]
