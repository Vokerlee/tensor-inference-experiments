from fractions import Fraction as F
import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from native_scalar_gate import (ScalarModel, UnsupportedArithmetic, calibration,
                                calibration_passes, constant, root_constant)


def exact_square(values):
    return sum((F(float(v)) ** 2 for v in np.asarray(values).flat), F(0))


@pytest.mark.parametrize('size', (1, 3, 16, 63, 1008, 46080))
def test_positive_norm_encloses_exact_dyadic_sum(size):
    values = np.ldexp((np.arange(size) % 97 - 48).astype(np.float32), -11)
    model = ScalarModel()
    low, high = model.norm(values)
    truth = exact_square(values)
    assert F(float(low)) ** 2 <= truth <= F(float(high)) ** 2
    assert model.work['mul'] == size
    assert model.work['add'] == size - 1


def test_outward_constants_and_roots_enclose_exact_values():
    for value in (F(1, 21), F(1, 201), F(127, 2 ** 17), F(128, 2 ** 24 - 128)):
        assert F(float(constant(value, False))) <= value <= F(float(constant(value, True)))
        assert F(float(root_constant(value))) ** 2 >= value


@pytest.mark.parametrize('denominator', (100, 6400))
def test_dyadic_table_is_exact_conservative_and_maximal(denominator):
    table = calibration(risk_denominator=denominator)
    j, s, resolution = table['j'], table['count'], table['resolution']
    assert table['enabled'] and F(table['lower_sum']) == F(3 * j, resolution)
    # Independent entropy calculation is a diagnostic cross-check of the
    # exact integer comparison, not the table's certification mechanism.
    q = j / (resolution * s)
    log_cdf = -s * (q * math.log(3 * q) + (1 - q) * math.log(1.5 * (1 - q)))
    assert log_cdf <= -math.log(denominator)
    assert calibration_passes(j, s, resolution, denominator)
    assert not calibration_passes(j + 1, s, resolution, denominator)


def test_small_count_or_bad_arithmetic_falls_back_instead_of_admitting():
    table = calibration(count=1, risk_denominator=100)
    assert not table['enabled']
    assert not ScalarModel().gate(np.ones(1, dtype=np.float32), 0, 0, 1, table, F(1, 20))[0]
    for bad in (np.array([np.inf], dtype=np.float32),
                np.array([np.finfo(np.float32).smallest_subnormal]),
                np.array([2. ** -80], dtype=np.float32)):
        with pytest.raises(UnsupportedArithmetic):
            ScalarModel().norm(bad)


def test_native_gate_is_on_the_conservative_side_of_exact_scalar_test():
    obs = np.array([.125, -.25, .375], dtype=np.float32)
    table = calibration()
    rho, kernel, zlow = np.float32(.001), np.float32(.002), np.float32(12)
    selected, lhs, rhs = ScalarModel().gate(obs, rho, kernel, zlow, table, F(1, 20))
    # The rounded LHS minus exact kernel radius bounds the statistical radius.
    assert (F(float(lhs)) - F(float(kernel))) ** 2 * F(table['lower_sum']) >= (
        math.sqrt(float(exact_square(obs))) + float(rho)) ** 2
    assert F(float(rhs)) <= F(float(zlow)) / 21
    assert selected == (lhs <= rhs)
