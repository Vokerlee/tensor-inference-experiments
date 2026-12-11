import itertools
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_probe_sampling import gate, joint_energies, price_minima


def test_zero_reference_observation_is_rejected_even_for_zero_error():
    assert not gate(0., 0., 1., 2., .1)
    assert gate(0., 1., 1., 2., .1)
    assert not gate(0., 1., 0., 2., .1)
    assert not gate(1., 1., 1., 2., .1)


def test_shared_collinear_error_has_exact_constant_ratio():
    y = np.array([[1., 2., 4.], [2., -1., 3.]])
    e, r = joint_energies(y, np.stack((y, y * 1.25)), 117, 219, banks=19, batch=8)
    np.testing.assert_array_equal(e[0], 0.)
    np.testing.assert_allclose(e[1], r[0] / 16, rtol=1e-14)
    assert np.any(r[0] != r[1])


def test_shared_anticorrelation_is_not_assumed_nonnegative():
    signs = np.array(list(itertools.product((-1., 1.), repeat=2)))
    a = np.square(signs @ np.array([1., -1.]))
    b = np.square(signs @ np.array([1., 1.]))
    assert np.mean((a - a.mean()) * (b - b.mean())) == -4.


def test_within_call_amortization_does_not_require_full_call_in_argument_sram():
    counts = np.full((4, 2, 2, 3, 5, 4, 127), 1024, dtype=np.uint16)
    table = np.ones((2, 3, 5, 127, 2))
    costs, _, profiles = price_minima(counts, (16, 2880, 1152), 1024, table)
    base = 2 / 9 + 12 / 23
    assert costs[0, 0, 0, 0, 0, 0, 4, 0, 1] == pytest.approx(base + 1 / 1024)
    assert costs[0, 1, 0, 0, 0, 0, 4, 0, 1] == pytest.approx(base + 2 / 1024)
    assert all(p["count42_high_arguments_bytes"] < 2 * 1024 ** 2 for p in profiles)
    # This schedule stages a BF16 view of the original W8 weight panel.
    # Two independent resident banks plus that panel exceed the shared SRAM.
    assert profiles[0]["count42_low_staged_arguments_bytes"] < 2 * 1024 ** 2
    assert profiles[1]["count42_low_staged_arguments_bytes"] > 2 * 1024 ** 2
    assert [p["count42_high_input_streams"] for p in profiles] == [2, 3]


def test_invalid_seeds_and_full_row_partition_are_rejected():
    with pytest.raises(ValueError):
        joint_energies(np.ones((1, 2)), np.ones((4, 1, 2)), 1, 1)
    counts = np.zeros((4, 2, 2, 3, 5, 4, 127), dtype=np.uint16)
    with pytest.raises(ValueError):
        price_minima(counts, (16, 2880, 1152), 1023, np.ones((2, 3, 5, 127, 2)))
