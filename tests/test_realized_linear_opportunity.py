from fractions import Fraction as F
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from realized_linear_opportunity import (aligned_intervals, residual_statistics,
                                        summary, weight_metadata)


def observe(source, candidate, codes, width):
    s, d, n = weight_metadata(np.array(codes, dtype=np.int32), width)
    stats = residual_statistics(np.array(source), np.array(candidate), width)
    t, a, powers = aligned_intervals(s, d, stats, [0] * len(n), n)
    return t, a, powers, summary(t, a)


def test_constant_residual_gives_a_nonzero_exact_action():
    t, a, powers, result = observe([[.25, .25]], [[0., 0.]], [[1, 1]], 2)
    assert F(int(t[0, 0]), 2 ** int(powers[0])) == -F(1, 2)
    assert int(a[0, 0]) == 0
    assert result['nonzero_correction_opportunities'] == 1


def test_sign_mixed_weights_hide_residual_direction():
    t, a, powers, result = observe([[.25, -.25]], [[0., 0.]], [[1, -1]], 2)
    assert int(t[0, 0]) == 0
    assert F(int(a[0, 0]), 2 ** int(powers[0])) == F(1, 2)
    assert result['no_action'] == 1


def test_logical_tail_is_not_padded():
    s, d, n = weight_metadata(np.array([[1] * 8 + [2] * 2]), 8)
    assert n == [8, 2]
    assert s.tolist() == [[8, 4]] and d.tolist() == [[0, 0]]


def test_alignment_preserves_cross_group_exact_cancellation():
    t, a, powers = aligned_intervals(np.array([[3, -2]]), np.array([[4, 6]]),
        [[(F(1, 4), F(-1, 4), F(1, 2)), (F(3, 8), F(0), F(1, 4))]], [-2, 1], [4, 2])
    unit = F(1, 2 ** int(powers[0]))
    assert int(t[0, 0]) * unit == F(3, 64) - F(3, 4)
    assert int(a[0, 0]) * unit == F(3, 32) + F(3, 4)


def test_invalid_or_non_dyadic_contracts_reject():
    with pytest.raises(ValueError):
        weight_metadata(np.array([[128]], dtype=np.int32))
    with pytest.raises(ValueError):
        residual_statistics(np.array([[np.inf]]), np.array([[0.]]))
    with pytest.raises(ValueError):
        aligned_intervals(np.array([[1]]), np.array([[0]]),
                          [[(F(1), F(0), F(1))]], [0], [3])
