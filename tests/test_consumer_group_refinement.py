from fractions import Fraction as F
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from consumer_group_refinement import (
    component_greedy_closure, group_statistics, mass_greedy, residual, select_groups,
)


def test_group_selection_can_beat_scalar_closure_and_mass_greedy():
    weights = [300, 1, 200, 200, 150, 149]
    assert select_groups(weights, 2, F(3, 2)) == (0,)
    assert len(mass_greedy(weights, 2, F(3, 2))) == 2
    assert len(component_greedy_closure(weights, 2, F(3, 2))) == 2


def test_actual_panel_width_has_a_narrow_boundary_witness():
    weights = [383] + [1] * 127 + [4] * 128 + [3] * 128
    threshold = 1 + F(891, 1406)
    masses, minima = group_statistics(weights, 128)
    assert residual(masses, minima, (0,)) == 1 + F(890, 1406)
    assert residual(masses, minima, (1,)) == 1 + F(892, 1406)
    assert select_groups(weights, 128, threshold) == (0,)
    assert len(mass_greedy(weights, 128, threshold)) == 2


def test_ties_and_unreachable_subunit_budget_fail_closed():
    weights = [1] * 8
    assert select_groups(weights, 2, F(99, 100)) == (0, 1, 2, 3)
    assert select_groups(weights, 2, 2) == ()
    selected = select_groups(weights, 2, 1)
    assert len(selected) == 3
    assert residual(*group_statistics(weights, 2), selected) == 1


def test_invalid_domains_are_rejected():
    for weights, width, threshold in (([], 2, 1), ([0, 0], 2, 1), ([-1, 2], 2, 1),
                                      ([1, 1], 1, 1), ([1, 1, 1], 2, 1), ([1, 1], 2, -1)):
        with pytest.raises(ValueError):
            select_groups(weights, width, threshold)
