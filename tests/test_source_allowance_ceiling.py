"""Hand checks of the exact scope of a zero-source allowance ceiling."""

from fractions import Fraction as F
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from native_scalar_gate import ScalarModel, calibration
from probe_source_allowance_ceiling import receiving_only_radius


def test_zero_source_keeps_outward_addition_instead_of_dropping_an_ulp():
    radius = receiving_only_radius(np.float32(1))
    assert radius == np.nextafter(np.float32(1), np.float32(np.inf))
    assert receiving_only_radius(0) == 0


def test_nonnegative_allowances_only_increase_the_same_gate_lhs():
    observation = np.ones((1, 63), dtype=np.float32) / 64
    table = calibration(63, 100)
    before = np.float32(0)
    was_rejected = False
    for source in (0., 1 / 64, 1 / 4, 1., 4.):
        radius = ScalarModel().operation('add', np.float32(1 / 64), np.float32(source))
        accepted, lhs, _ = ScalarModel().gate(observation, np.float32(1 / 128), radius, np.float32(10), table, F(1, 20))
        assert lhs >= before
        assert not (was_rejected and accepted)
        was_rejected = was_rejected or not accepted
        before = lhs
    assert was_rejected
