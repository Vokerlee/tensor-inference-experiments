"""Independent exact-dyadic energy bounds and source-only mode selection."""

from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_energy_budget import align_squares, select_energy_budget
from spatial_precision import dequantize, haar


def test_directed_alignment_matches_exact_rationals_across_large_exponent_gaps():
    statistics = np.array([0, 1, 7, 256 * 127**2, 11], dtype=np.uint64)
    exponents = np.array([-1000, -100, 0, 17, 18], dtype=np.int32)
    lower, upper = align_squares(statistics, exponents, np.array(18, dtype=np.int32))
    for s, e, lo, hi in zip(statistics, exponents, lower, upper):
        exact = Fraction(int(s), 1 << int(2 * (18 - e)))
        assert int(lo) == exact.numerator // exact.denominator
        assert int(hi) == -(-exact.numerator // exact.denominator)


@pytest.mark.parametrize("size", (2, 4, 8))
def test_selected_energy_contract_by_independent_reconstructed_coefficients(size):
    rng = np.random.default_rng(size)
    x = rng.normal(size=(2, size, size, 384)).astype(np.float32)
    # Wide per-channel scale variation exercises directed group alignment.
    x[..., 256:] *= 2**-14
    selected = select_energy_budget(x, tolerance_bits=4)
    fine = dequantize(haar(x), 8).astype(np.float64)
    error = np.square(selected.values.astype(np.float64) - fine).sum((1, 2, 3))
    norm = np.square(fine).sum((1, 2, 3))
    decoded_upper = np.ldexp(
        selected.upper_error.astype(np.float64), selected.unit_exponent
    )
    decoded_lower = np.ldexp(
        selected.lower_norm.astype(np.float64), selected.unit_exponent
    )
    assert np.all(error <= decoded_upper)
    assert np.all(decoded_lower <= norm)
    assert np.all(selected.upper_error <= selected.lower_norm >> 4)
    assert np.all(error <= norm / 16)
    assert selected.squares_observed == 3 * 2 * size * size * 512
    decoded_fine = np.ldexp(
        selected.fine_codes.reshape(2 * size * size, 2, 256).astype(np.float32),
        selected.fine_exponents.reshape(2 * size * size, 2)[..., None],
    ).reshape(2, size, size, 512)[..., :384]
    np.testing.assert_array_equal(decoded_fine, fine)
    assert not selected.fine_codes[..., 384:].any()


def test_zero_and_constant_tiles_elide_only_zero_detail_rows():
    for value in (0, 1):
        x = np.full((1, 8, 8, 256), value, np.float32)
        selected = select_energy_budget(x, tolerance_bits=16)
        assert np.count_nonzero(selected.widths) == 1
        assert selected.upper_error[0] == 0
        np.testing.assert_array_equal(haar(selected.values, inverse=True), x)


def test_identity_control_has_its_own_direct_source_energy_contract():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(1, 4, 4, 256)).astype(np.float32)
    result = select_energy_budget(x, tolerance_bits=4, use_haar=False)
    fine = dequantize(x, 8).astype(np.float64)
    error = np.square(result.values.astype(np.float64) - fine).sum()
    assert error <= np.square(fine).sum() / 16
