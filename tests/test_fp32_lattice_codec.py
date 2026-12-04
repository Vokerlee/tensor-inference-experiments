"""Independent exact-rational checks of FP32 bitfield admission."""

from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fp32_lattice_codec import lattice_integers, restore_integers


def rational_reference(word, ell):
    value = np.array([word], dtype=np.uint32).view(np.float32)[0]
    if not np.isfinite(value) or int(word) == 0x80000000:
        return None
    result = Fraction(float(value)) / (Fraction(2) ** int(ell))
    if result.denominator != 1 or not -(1 << 23) <= result < (1 << 23):
        return None
    return int(result)


def test_random_bits_against_independent_exact_rationals():
    random = np.random.default_rng(20261204)
    words = random.integers(0, 1 << 32, (1024, 8), dtype=np.uint32)
    exponents = random.integers(-180, 130, 1024, dtype=np.int16)
    values, accepted = lattice_integers(words.view(np.float32), exponents)
    for row in range(len(words)):
        for lane in range(words.shape[1]):
            expected = rational_reference(words[row, lane], exponents[row])
            assert bool(accepted[row, lane]) == (expected is not None)
            if expected is not None:
                assert values[row, lane] == expected


def test_all_finite_bf16_patterns_on_exact_and_shifted_grids():
    words = np.arange(65536, dtype=np.uint32) << np.uint32(16)
    finite = ((words >> np.uint32(23)) & np.uint32(255)) != 255
    words = words[finite & (words != 0x80000000)]
    values = words.view(np.float32).reshape(-1, 1)
    exponent = ((words >> np.uint32(23)) & 255).astype(np.int32)
    grid = np.where(exponent == 0, -149, exponent - 150)
    for offset in (-4, 0, 8, 24):
        ell = grid + offset
        integers, flags = lattice_integers(values, ell)
        selected = flags[:, 0]
        normalized = np.ldexp(values.astype(np.float64), -ell[:, None])
        expected = (
            (normalized == np.rint(normalized))
            & (normalized >= -(1 << 23))
            & (normalized < (1 << 23))
        )
        np.testing.assert_array_equal(flags, expected)
        restored = restore_integers(integers[selected], ell[selected])
        assert restored.tobytes() == values[selected].tobytes()
        if offset == 8:
            assert selected.all()
        if offset == 24:
            assert selected.sum() == 1  # only +0 survives this coarse grid


def test_signed_limits_subnormal_and_special_payloads():
    integers = np.array([[-(1 << 23), (1 << 23) - 1, 0]], dtype=np.int32)
    for ell in (-149, -100, 0, 100):
        restored = restore_integers(integers, np.array([ell]))
        q, valid = lattice_integers(restored, np.array([ell]))
        assert valid.all()
        np.testing.assert_array_equal(q, integers)
    specials = np.array(
        [[0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00013, 0x7F800013]],
        dtype=np.uint32,
    ).view(np.float32)
    _, valid = lattice_integers(specials, np.array([-32768]))
    assert valid.tolist() == [[True, False, False, False, False, False]]
    subnormal = restore_integers(np.array([[1 << 23]], np.int32) * -1, [-172])
    assert subnormal.view(np.uint32).item() == 0x80000001
    for q, ell in [(1, -150), (3, -150), (1, 128)]:
        with pytest.raises(ValueError, match="exact finite"):
            restore_integers(np.array([[q]], np.int32), [ell])


def test_integer_grid_validation_and_positive_limit_rejection():
    value = np.array([[1 << 23, -(1 << 23)]], np.float32)
    q, valid = lattice_integers(value, [0])
    assert valid.tolist() == [[False, True]]
    assert q[0, 1] == -(1 << 23)
    for ell in ([32768], [-32769], [0.5], [0, 1]):
        with pytest.raises(ValueError):
            lattice_integers(value, ell)
