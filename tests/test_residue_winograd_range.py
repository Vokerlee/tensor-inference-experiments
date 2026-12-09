"""Integer transform identities, certified lifts and strict range boundaries."""

from math import prod

import numpy as np
import pytest

from residue_winograd_range import (
    MODULI, current_intervals, direct_outputs, modular_outputs, reconstruct, residue_counts,
)


def test_modular_f4_reconstructs_exact_signed_convolution():
    rng = np.random.default_rng(2026120916)
    for channels in (1, 32, 256):
        source = rng.integers(-127, 128, (2, channels, 6, 6), dtype=np.int8)
        weights = rng.integers(-127, 128, (3, channels, 3, 3), dtype=np.int8)
        intervals = current_intervals(source, weights)
        reference = direct_outputs(source, weights)
        outputs = [modular_outputs(source, weights, p) for p in MODULI]
        for output, modulus in zip(outputs, MODULI, strict=True):
            np.testing.assert_array_equal(output, reference % modulus)
        actual = reconstruct(outputs, intervals["lower"][..., None, None],
                             intervals["upper"][..., None, None])
        np.testing.assert_array_equal(actual, reference)


def test_noncentered_interval_can_save_a_residue_without_translating_operands():
    moduli = MODULI[:2]
    period = prod(moduli)
    target = np.array([3 * period + 17], dtype=np.int64)
    assert residue_counts(2 * target)[0] > 2
    assert residue_counts(np.array([20]))[0] == 1
    result = reconstruct([target % p for p in moduli], target - 10, target + 10, moduli)
    np.testing.assert_array_equal(result, target)
    with pytest.raises(ValueError):
        reconstruct([target % p for p in moduli], target - period, target, moduli)


def test_all_modulus_thresholds_are_strict_and_invalid_bases_rejected():
    period = 1
    for count, modulus in enumerate(MODULI, 1):
        period *= modulus
        assert residue_counts(np.array([period - 1]))[0] == count
        if count < len(MODULI):
            assert residue_counts(np.array([period]))[0] == count + 1
        else:
            with pytest.raises(ValueError):
                residue_counts(np.array([period]))
    with pytest.raises(ValueError):
        residue_counts(np.array([1]), (9, 25))


def test_scalar_headers_bound_every_output_without_computing_it():
    source = np.full((2, 32, 6, 6), 91, dtype=np.int8)
    source[1, :, :, ::2] = 87
    weights = np.arange(2 * 32 * 9).reshape(2, 32, 3, 3) % 31 - 15
    weights = weights.astype(np.int8)
    bounds = current_intervals(source, weights)
    reference = direct_outputs(source, weights)
    assert np.all(reference >= bounds["lower"][..., None, None])
    assert np.all(reference <= bounds["upper"][..., None, None])
    assert np.all(bounds["upper"] - bounds["lower"] <= 2 * bounds["symmetric"])


def test_native_panel_selector_never_improves_by_using_reference_outputs():
    from probe_residue_winograd_range import screen_group

    rng = np.random.default_rng(2026120917)
    source = rng.integers(-127, 128, (2, 32, 6, 6), dtype=np.int8)
    weights = rng.integers(-127, 128, (129, 32, 3, 3), dtype=np.int8)
    result = screen_group(source, weights)
    assert result["live_interval_panel_counts"].shape == (2, 2)
    assert np.all(result["live_interval_vectors"] <= result["live_symmetric_vectors"])
    assert np.all(result["live_symmetric_vectors"] <= result["static_vectors"])
    assert np.all(result["best_vectors"] <= result["f2_vectors"])
    assert np.all(result["strong_f2_vectors"] <= result["f2_vectors"])
    assert np.all(result["strong_best_vectors"] <= result["strong_f2_vectors"])
