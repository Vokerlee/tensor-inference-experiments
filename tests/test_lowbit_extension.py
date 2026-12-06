from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from lowbit_extension import encode, extension
from shared_zero_cohorts import quantize


@pytest.mark.parametrize("bits", [4, 5, 6, 8])
def test_direct_grids_match_independent_existing_pot_reference_with_tail(bits):
    x = np.random.default_rng(42).normal(size=(3, 390)).astype(np.float32)
    x[0] = 0
    result = encode(x, outputs=384, policy=f"uniform{bits}")
    expected, exponent = quantize(np.pad(x, ((0, 0), (0, 122))), bits)
    np.testing.assert_array_equal(result.codes.reshape(3, -1), expected)
    np.testing.assert_array_equal(result.exponents, exponent)
    assert result.counts["total_encoder_values"] == 2 * 390


def test_all_signed_five_bit_codes_recover_with_virtual_sign_extension():
    q = np.arange(-15, 16, dtype=np.int8)
    low, mask = extension(q)
    assert low.min() == -8 and low.max() == 7
    assert np.count_nonzero(mask) == 15
    with pytest.raises(ValueError):
        extension(np.array([16], np.int8))


@pytest.mark.parametrize("lanes", [1, 16, 128, 256])
def test_causal_modes_match_complete_degree_oracle_and_never_lose_tail(lanes):
    x = np.random.default_rng(18).normal(size=(5, 390)).astype(np.float32)
    x[0] = 0
    x[1] *= 32
    result = encode(x, outputs=768, policy="width16", lanes=lanes)
    padded = np.pad(x, ((0, 0), (0, 122)))
    fine, ef = quantize(padded, 5)
    coarse, ec = quantize(padded, 4)
    fine, coarse = fine.reshape(5, 2, 256), coarse.reshape(5, 2, 256)
    d = ((fine < -8) | (fine > 7)).sum(axis=-1)
    limit = np.array([16 * 256 // 768, 16 * 134 // 768])
    selected = (d <= limit) & np.any(padded.reshape(5, 2, 256), axis=-1)
    np.testing.assert_array_equal(result.fine, selected)
    np.testing.assert_array_equal(
        result.codes, np.where(selected[..., None], fine, coarse)
    )
    np.testing.assert_array_equal(result.exponents, np.where(selected, ef, ec))


def test_negative_eight_needs_no_extension_and_keeps_fine_exponent():
    x = np.full((1, 256), -8, np.float32)
    result = encode(x, outputs=128, policy="fixed8")
    assert result.fine.all() and result.exponents.item() == 0
    assert result.counts["virtual_sign_positions"] == 0
    np.testing.assert_array_equal(result.codes, -8)


def test_early_rejection_and_zero_budget_skip_the_unneeded_trial():
    x = np.full((1, 256), 15, np.float32)
    fixed = encode(x, outputs=128, policy="fixed8")
    assert fixed.counts["fine_encoder_values"] == 128
    assert fixed.counts["coarse_encoder_values"] == 256
    assert fixed.counts["rejected_before_full_trial_groups"] == 1
    bypass = encode(x[:, :3], outputs=4096, policy="width16")
    assert bypass.counts["fine_encoder_values"] == 0
    assert bypass.counts["coarse_encoder_values"] == 3


def test_unknown_policy_and_nonfinite_sources_are_rejected():
    with pytest.raises(ValueError):
        encode(np.ones((1, 256), np.float32), outputs=128, policy="bad")
    with pytest.raises(ValueError):
        encode(np.full((1, 256), np.nan, np.float32), outputs=128, policy="fixed8")
