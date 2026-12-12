"""Hand anchors for capacity, exact sums and independent routing replay."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from rounding_copy_oracle import logical_storage, score_lattice, select_copies


def test_capacity_conflict_and_zero_tie():
    scores = [[0, 9], [9, 0]]
    assert select_copies(scores, 1) == dict(sse=9, subset=[0], route=[0, 0])
    assert select_copies(scores, 2) == dict(sse=0, subset=[0, 1], route=[0, 1])
    assert select_copies([[0, 0], [0, 0]], 2) == dict(sse=0, subset=[0], route=[0, 0])


def test_exact_sum_changes_a_float_tie():
    tables = [[[float(2**53), 1.0], [float(2**53), 0.0]]]
    exponent, encoded = score_lattice(tables)
    assert exponent == 0
    assert select_copies(encoded[0], 1) == dict(sse=2**53, subset=[1], route=[1, 1])


def test_fractional_units_and_storage():
    tables = [[[0.25, 0.5], [0.5, 0.25]]]
    assert score_lattice(tables) == (-2, [[[1, 2], [2, 1]]])
    assert logical_storage(32, 2, 4, 2) == dict(code_bytes=32, shared_scale_bytes=4, route_bytes=1)
    assert logical_storage(32, 2, 8, 1) == dict(code_bytes=32, shared_scale_bytes=4, route_bytes=0)


def test_reject_invalid_scores():
    for value in [-1, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            score_lattice([[[value]]])
    with pytest.raises(ValueError):
        select_copies([[1], [1, 2]], 2)
