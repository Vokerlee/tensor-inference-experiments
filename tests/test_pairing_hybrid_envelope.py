from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pairing_hybrid_envelope import envelope, reference_lower


def test_mandatory_pair_failure_does_not_exclude_a_useful_hybrid():
    result = envelope([0, 3], [1, 1], [1, 1])
    assert result['mandatory_pair_aggregate_excluded']
    assert result['mandatory_pair_relative_gain_cap'] == '0'
    assert result['hybrid_error_floor'] == '1'
    assert result['hybrid_relative_gain_cap'] == '1/2'


def test_pair_floor_above_every_reference_leaves_zero_gain():
    result = envelope([2, 4], [1, 2], [1, 2])
    assert result['hybrid_relative_gain_cap'] == result['hybrid_absolute_gain_cap'] == '0'


def test_zero_reference_and_loose_floors_are_distinct():
    assert envelope([0, 1], [0, 0], [0, 0])['hybrid_relative_gain_cap'] == '0'
    assert envelope([0, 0], [1, 1], [1, 1])['hybrid_relative_gain_cap'] == '1'
    # A ceiling of one does not promise that any pair law attains its floor.
    assert envelope([0], [0], [1])['hybrid_relative_gain_cap'] == '1'


def test_scalar_young_enclosures_cover_complete_rational_witnesses():
    epsilon = F(1, 4)
    for observed, error in product((F(-2), F(-1, 2), F(), F(1, 2), F(2)), repeat=2):
        radius_squared = error * error
        true_squared = (observed - error)**2
        lower = reference_lower(observed**2, radius_squared, epsilon)
        upper = (1 + epsilon) * observed**2 + (1 + 1 / epsilon) * radius_squared
        assert lower <= true_squared <= upper


def test_invalid_intervals_and_squares_reject():
    with pytest.raises(ValueError):
        reference_lower(-1, 0)
    with pytest.raises(ValueError):
        envelope([1], [2], [1])
    with pytest.raises(ValueError):
        envelope([], [], [])
