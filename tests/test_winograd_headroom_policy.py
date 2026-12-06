from fractions import Fraction
from math import isqrt
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from producer_exact_winograd import reconcile_k
from producer_grid import GridWindows, quantize
from producer_headroom_headers import pack, statistics
from winograd_headroom_policy import certificate, reconcile, scaled, select


def encoded(values):
    flat = values.reshape(-1, 128)
    grid = quantize(torch.from_numpy(flat[:, :, None, None]), group=128, spatial=1)
    codes = grid.codes.numpy()[:, :, 0, 0].reshape(values.shape)
    e = grid.exponents.numpy()[:, 0, 0, 0].reshape(values.shape[:-1])
    stat = statistics(values, codes, e)
    return codes, e, stat


def test_directed_integer_certificate_bounds_source_norm_and_both_errors():
    rng = np.random.default_rng(42)
    values = rng.normal(size=(3, 32, 128)).astype(np.float32)
    values *= np.exp2(rng.integers(-130, 120, size=(3, 32, 1))).astype(np.float32)
    values = torch.from_numpy(values).to(torch.bfloat16).float().numpy()
    codes, e, stat = encoded(values)
    for mode in ("compact", "wide-taps", "exponent-only"):
        for row in range(3):
            taps = (stat.code_energy[row], stat.residual_q8_squared_upper[row])
            for h in range(7):
                result = certificate(stat.packets[row], h, mode=mode, taps=taps)
                aligned, reference = reconcile(codes[row], e[row], h)
                assert result.reference_exponent == reference
                # Exact rational oracle, independent of fixed-point summation.
                fine = [
                    Fraction(int(q))
                    * Fraction(2) ** int(exponent - result.anchor_exponent)
                    for cell, exponent in zip(codes[row], e[row])
                    for q in cell
                ]
                original = [
                    Fraction(float(x)) / Fraction(2) ** result.anchor_exponent
                    for x in values[row].ravel()
                ]
                approximate = [
                    Fraction(int(q))
                    * Fraction(2) ** int(reference - result.anchor_exponent)
                    for q in aligned.ravel()
                ]
                assert sum(x * x for x in fine) >= Fraction(
                    result.energy_lower_q32, 1 << 32
                )
                assert sum((x - y) ** 2 for x, y in zip(original, fine)) <= Fraction(
                    result.birth_error_upper_q32, 1 << 32
                )
                assert sum((x - y) ** 2 for x, y in zip(approximate, fine)) <= Fraction(
                    result.alignment_error_upper_q32, 1 << 32
                )


def test_selected_headroom_respects_actual_window_error_and_fallback_is_explicit():
    rng = np.random.default_rng(7)
    values = rng.normal(size=(64, 32, 128)).astype(np.float32)
    values *= np.exp2(rng.integers(-3, 4, size=(64, 32, 1))).astype(np.float32)
    values = torch.from_numpy(values).to(torch.bfloat16).float().numpy()
    codes, e, stat = encoded(values)
    accepted = failed = 0
    for denominator in (25, 50, 100, 200):
        for row in range(64):
            h, cert = select(stat.packets[row], 1, denominator)
            if h == -1:
                assert cert is None
                failed += 1
                continue
            accepted += 1
            aligned, reference = reconcile(codes[row], e[row], h)
            actual = np.ldexp(aligned.astype(np.float64), int(reference))
            error = np.linalg.norm(actual - values[row]) / np.linalg.norm(values[row])
            assert error <= 1 / denominator
            assert all(
                not certificate(stat.packets[row], k).accepts(1, denominator)
                for k in range(h)
            )
    assert accepted and failed


def test_h6_matches_frozen_torch_alignment_with_padding_and_extreme_shifts():
    rng = np.random.default_rng(88)
    codes = rng.integers(-127, 128, size=(2, 384, 4, 4), dtype=np.int8)
    codes[:, 256:] = 0
    exponents = rng.integers(-139, 123, size=(2, 3, 4, 4), dtype=np.int32)
    prior = reconcile_k(
        GridWindows(torch.from_numpy(codes), torch.from_numpy(exponents), 128)
    )
    padded = np.pad(codes, ((0, 0), (0, 128), (0, 0), (0, 0)))
    metadata = np.pad(exponents, ((0, 0), (0, 1), (0, 0), (0, 0)))
    cells = (
        padded.reshape(2, 2, 2, 128, 4, 4)
        .transpose(0, 1, 2, 4, 5, 3)
        .reshape(2, 2, 32, 128)
    )
    aligned, reference = reconcile(cells, metadata.reshape(2, 2, 32), 6)
    restored = (
        aligned.reshape(2, 2, 2, 4, 4, 128)
        .transpose(0, 1, 2, 5, 3, 4)
        .reshape(padded.shape)
    )
    np.testing.assert_array_equal(restored, prior.codes.numpy())
    np.testing.assert_array_equal(reference, prior.exponents.numpy())


def test_zero_codes_do_not_silently_discard_positive_birth_error():
    e = np.zeros(32, np.int32)
    logarithm = np.full(32, 31, np.int32)
    buckets = np.zeros(32, np.int32)
    packets = pack(e, logarithm, buckets)
    assert select(packets, 1, 200)[0] == 0
    buckets[0] = 1
    packets = pack(e, logarithm, buckets)
    assert select(packets, 1, 25)[0] == -1


def test_ceil_roots_and_rational_acceptance_agree_with_exact_inequality():
    # An adversarial square just beyond a power-of-two tests directed rounding.
    from winograd_headroom_policy import Certificate, ceil_sqrt

    for value in (0, 1, 2, (1 << 58) - 1):
        root = ceil_sqrt(value)
        assert root**2 >= value and (root == 0 or (root - 1) ** 2 < value)
        assert isqrt(value) ** 2 <= value
    assert not Certificate(0, 0, 10000, 1, 0).accepts(1, 100)
    assert Certificate(0, 0, 10404, 1, 0).accepts(1, 100)
    with pytest.raises(ValueError):
        select(np.zeros(33, np.uint16), 1, 100)
    with pytest.raises(ValueError):
        select(np.zeros(32, np.uint16), 1.0, 100)


def test_directed_rescaling_needs_no_denominator_wider_than_uint64():
    for exponent in range(-600, 33):
        for value in (0, 1, 128, 2064512, (1 << 21)):
            exact = Fraction(value) * Fraction(2) ** (exponent + 32)
            if exact >= 1 << 64:
                with pytest.raises(ValueError):
                    scaled(value, exponent, upper=True)
                continue
            assert (
                scaled(value, exponent, upper=False)
                == exact.numerator // exact.denominator
            )
            assert scaled(value, exponent, upper=True) == -(
                (-exact.numerator) // exact.denominator
            )
    with pytest.raises(ValueError):
        scaled(1 << 64, 0, upper=False)
