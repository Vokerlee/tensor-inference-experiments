import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from norm_probe_sampling import candidate, confidence_interval, projection_energies


def test_finite_negative_tail_does_not_round_probability_to_one():
    values = np.array([[-2.0**-100, 127.0, 0.0]], dtype=np.float64)
    actual = candidate(values, seed=29)
    assert actual[0, 0] in (-1.0, 0.0)
    assert actual[0, 1] == 127 and actual[0, 2] == 0


def test_grid_points_and_zero_group_are_deterministic():
    values = np.zeros((2, 257))
    values[0, :3] = [-127, 0, 127]
    for seed in (None, 1, 3):
        np.testing.assert_array_equal(candidate(values, seed), values)


def test_single_coordinate_probe_energy_is_exact_for_every_bank():
    output = np.array([[2.0], [-3.0]])
    energies = projection_energies(output, 17, banks=7, counts=(1, 3, 5), batch=2)
    np.testing.assert_array_equal(energies, np.tile([13, 39, 65], (7, 1)))


def test_saved_probe_seed_replays_the_same_declared_batch_law():
    output = np.array([[1., 2., -4.], [3., 0., 1.]])
    first = projection_energies(output, 21, banks=17, counts=(1, 3), batch=4)
    np.testing.assert_array_equal(first, projection_energies(output, 21, banks=17, counts=(1, 3), batch=4))
    assert np.all(np.diff(first, axis=1) >= 0)


def test_simultaneous_interval_accounts_for_comparison_count():
    low, high = confidence_interval(0, 1024, comparisons=3456, failure=.01)
    assert low == 0
    assert math.isclose(float(high), math.sqrt(math.log(691200) / 2048))
    assert high < 4 / 33


@pytest.mark.parametrize("count", [-1, 11])
def test_invalid_success_count_is_rejected(count):
    with pytest.raises(ValueError):
        confidence_interval(count, 10)
