"""Hand-derived endpoints and domain boundaries for the finite observer."""

from fractions import Fraction as F
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from finite_dither_law import coefficient_code, decoded, normalized_moments, phase_code
from finite_dither_native import assemble, fixed_shifts, pack_bank, packed_product
from native_scalar_gate import UnsupportedArithmetic


def test_half_up_centering_and_negative_ties_have_hand_exact_answers():
    q = [coefficient_code(2, 2, u, 4) for u in (-2, -1, 0, 1)]
    assert q == [0, 0, 1, 1]
    errors = [decoded(v, u, 1, 4) - F(1, 2) for v, u in zip(q, (-2, -1, 0, 1), strict=True)]
    assert errors == [F(-1, 8), F(-3, 8), F(3, 8), F(1, 8)]
    assert sum(errors) == 0
    assert coefficient_code(-3, 2, -2, 4) == -1
    assert normalized_moments(4) == (F(5, 64), F(41, 4096))


def test_headroom_and_alphabet_mismatch_reject_instead_of_clipping():
    with pytest.raises(ValueError):
        coefficient_code(511, 2, 1, 4)
    with pytest.raises(ValueError):
        coefficient_code(1, 3, 0, 4)
    with pytest.raises(ValueError):
        phase_code(0, 128)
    with pytest.raises(ValueError):
        phase_code(0, 0, 3)
    w = np.full((254, 1), 127, dtype=np.int32)
    w[-1] = 125
    assert fixed_shifts(w)[0].tolist() == [8]
    w[-1] = 126
    with pytest.raises(UnsupportedArithmetic):
        fixed_shifts(w)


def test_full_signed_observer_preserves_minus128_and_physical_frame():
    d = np.full((2, 256), 64, dtype=np.int32)
    bank = np.zeros((128, 256), dtype=np.int32)
    bank[63] = -128
    frame = packed_product(d, np.zeros((2, 1), dtype=np.int32), bank, np.zeros(1, dtype=np.int32))
    assert frame.shape == (2, 128)
    np.testing.assert_array_equal(frame[:, 63], -(2 ** 21))
    np.testing.assert_array_equal(assemble(frame)[:, 0], 8192)
    bank[63, 0] = 128
    with pytest.raises(UnsupportedArithmetic):
        packed_product(d, np.zeros((2, 1), dtype=np.int32), bank, np.zeros(1, dtype=np.int32))


def test_unsupported_normal_range_and_wrong_direction_count_fail_closed():
    bank = np.ones((128, 1), dtype=np.int32)
    with pytest.raises(UnsupportedArithmetic):
        packed_product(np.ones((1, 1), dtype=np.int32), np.array([[-127]]), bank, np.array([0]))
    with pytest.raises(UnsupportedArithmetic):
        pack_bank(np.zeros((64, 1), dtype=np.int32), np.array([0]), np.zeros((64, 1), dtype=np.int32))
    with pytest.raises(UnsupportedArithmetic):
        packed_product(np.array([[65]], dtype=np.int32), np.array([[0]]), bank, np.array([0]))
