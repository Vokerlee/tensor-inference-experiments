"""Strict signs, zeros and exact sums at the stored-value boundary."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from copy_frame_application import source_comparison


def test_strict_boundary_and_zero_high_distance():
    assert not source_comparison([.5, .5], [2.], 2., 1.)["excluded"]
    assert source_comparison([.5, .5], [2.], 2.0000000000000004, 1.)["excluded"]
    assert source_comparison([1.], [0.], 1., 1.)["excluded"]
    assert not source_comparison([0.], [0.], 1., 1.)["excluded"]


def test_exact_sum_keeps_term_below_binary64_ulp():
    result = source_comparison([2.0**53, 1.], [2.0**53], 1., 1.)
    assert result["margin"] == [1, 1] and result["excluded"]


def test_nonfinite_or_negative_values_rejected():
    for value in [-1., float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            source_comparison([value], [1.], 1., 1.)
