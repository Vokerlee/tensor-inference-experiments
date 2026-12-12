"""Analytical anchors for source sharing, rank and quantizer floor scope."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from copy_frame_floor import copy_frontier, subset_geometry


def test_orthogonal_panels_relax_shared_source_floor():
    weight = np.array([[1., 1.], [1., -1.]])
    result = copy_frontier(subset_geometry(weight, 1))
    assert result["one_copy"] == pytest.approx(2)
    assert result["two_copies"] == 0
    x = np.array([.5, .5])
    codes = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    assert min(np.linalg.norm(weight @ (q - x))**2 for q in codes) == pytest.approx(1)
    assert sum(min(float(weight[j] @ (q - x))**2 for q in codes) for j in range(2)) == 0


def test_complete_identity_panels_keep_floor_with_two_copies():
    result = copy_frontier(subset_geometry(np.tile(np.eye(2), (3, 1)), 2))
    assert result["one_copy"] == pytest.approx(3)
    assert result["two_copies"] == pytest.approx(3)
    assert len(result["partitions"]) == 4
    assert result["independent_panel_floor"] == pytest.approx(3)


def test_scalar_source_has_no_copy_floor_relaxation():
    result = copy_frontier(subset_geometry(np.array([[1.], [2.], [3.]]), 1))
    assert result["one_copy"] == pytest.approx(14)
    assert all(row["lower"] == pytest.approx(14) for row in result["partitions"])


def test_rank_deficient_and_partial_panel_domains():
    geometry = subset_geometry(np.ones((3, 4)), 2)
    result = copy_frontier(geometry)
    assert all(row["structural_zero"] for row in geometry["subsets"])
    assert result["source_error_ratio_thresholds"] == [None, None]
    assert [row["rows"] for row in geometry["subsets"]] == [0, 2, 1, 3]


def test_invalid_or_unbounded_domains_rejected():
    for value, width in [(np.ones(3), 1), (np.ones((0, 2)), 1),
                         (np.array([[np.inf]]), 1), (np.eye(2), 0),
                         (np.ones((9, 1)), 1)]:
        with pytest.raises(ValueError):
            subset_geometry(value, width)
