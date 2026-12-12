"""Finite observation intervals, signed safe coefficients and stored formats."""

from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compact_dual_observer import compile_format, observe
from native_scalar_gate import UnsupportedArithmetic


def test_formats_and_signed_guard_against_exact_functionals():
    g = np.array([3.125, -2.75, .03125, 0., 1.001953125])
    for kind in ("fp32", "bf16", "int8"):
        _, decoded, _, _, rho = compile_format(g, kind)
        for signed in product((-1, 0, 1), repeat=5):
            e = np.array(signed, dtype=np.float32) / 16
            result = observe(e, decoded, rho, np.float32(2))
            truth = sum(F(float(a)) * F(float(b)) for a, b in zip(e, g, strict=True))
            z, r, c = [F(result[key]) for key in ("estimate", "radius", "coefficient")]
            assert z - r <= truth <= z + r
            assert 2 * c * truth - 2 * c * c >= 0


def test_group_tail_and_exact_zero_are_retained():
    g = np.ones(259, dtype=np.float64)
    _, decoded, scales, eps, rho = compile_format(g, "int8")
    assert len(scales) == len(eps) == 2
    e = np.zeros(259, dtype=np.float32)
    assert observe(e, decoded, rho, np.float32(1))["coefficient"] == 0
    e[-1] = .25
    result = observe(e, decoded, rho, np.float32(1))
    assert 0 < result["coefficient"] <= .25


def test_invalid_and_subnormal_states_fail_closed():
    with pytest.raises(ValueError):
        compile_format([1], "int4")
    with pytest.raises(UnsupportedArithmetic):
        observe(np.array([2. ** -120], dtype=np.float32), np.array([2. ** -20], dtype=np.float32), [0], np.float32(1))
