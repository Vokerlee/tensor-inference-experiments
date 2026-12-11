"""Independent analytical anchors for finite-law numerical MGF diagnostics."""

from fractions import Fraction
import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bernoulli_mgf import (
    cohort_profile, grouped_proxies, law_table, radius_squared, receiver_profile,
)


def half_group(length):
    return {"group_variance": np.array([[[length / 4]]]),
            "group_maximum": np.array([[[0.25]]]),
            "group_mean": np.array([[[length / 4]]]),
            "exponents": np.zeros((1, 1, 1), dtype=np.int32)}


def test_optimal_two_sided_coefficient_and_half_probability_limit():
    variance, proxy, _ = law_table()
    assert proxy[0] == 0 and proxy[128] == 0.25
    assert variance[64] == 3 / 16
    assert proxy[64] == pytest.approx(1 / (4 * math.log(3)))
    t = 2 * math.log(3)
    mgf = 0.75 * math.exp(-t / 4) + 0.25 * math.exp(3 * t / 4)
    assert mgf == pytest.approx(math.exp(proxy[64] * t * t / 2))


def test_all_hull_segments_support_every_finite_probability_point():
    variance, proxy, hull = law_table()
    for left, right in zip(hull[:-1], hull[1:], strict=True):
        slope = (proxy[right] - proxy[left]) / (variance[right] - variance[left])
        line = proxy[left] + slope * (variance - variance[left])
        assert np.all(line >= proxy - 1e-12)


@pytest.mark.parametrize("length", [64, 128, 256])
def test_valid_group_length_and_identity_receiver(length):
    source = grouped_proxies(half_group(length), np.array([length]))
    profile = receiver_profile(source["hull"], 1)
    assert profile["mean"].item() == length / 4
    assert profile["operator"].item() == 0.25
    assert profile["squared_trace"].item() == length / 16
    alpha = 0.01
    expected = length / 4 + 2 * math.sqrt(length / 16 * math.log(100)) + math.log(100) / 2
    actual = radius_squared(profile, np.zeros((1, 1)), alpha)
    assert actual.item() == pytest.approx(expected)


def test_cohort_operator_uses_block_maximum_and_trace_uses_sum():
    profile = {"mean": np.array([[2.0, 3.0]]),
               "operator": np.array([[0.5, 0.25]]),
               "squared_trace": np.array([[1.0, 0.75]])}
    whole = cohort_profile(profile)
    assert whole["mean"].item() == 5
    assert whole["operator"].item() == 0.5
    assert whole["squared_trace"].item() == 1.75


def test_all_deterministic_coordinates_have_zero_centered_proxy():
    fields = half_group(64)
    fields["group_variance"].fill(0)
    fields["group_maximum"].fill(0)
    fields["group_mean"].fill(0)
    for source in grouped_proxies(fields, np.array([64])).values():
        assert not source["mean"].any() and not source["maximum"].any()
        assert radius_squared(receiver_profile(source, 1), np.array([[9.0]]), 0.01).item() == 9


def test_non_grid_saved_maximum_is_rejected():
    fields = half_group(64)
    fields["group_maximum"].fill(0.24999)
    fields["group_variance"].fill(1)
    fields["group_mean"].fill(1)
    with pytest.raises(ValueError, match="finite probability grid"):
        grouped_proxies(fields, np.array([64]))


@pytest.mark.parametrize("risk", [0, 1, -0.5])
def test_invalid_risk_rejects(risk):
    with pytest.raises(ValueError, match="Risk"):
        radius_squared({"mean": np.ones(1), "operator": np.ones(1),
                        "squared_trace": np.ones(1)}, np.zeros(1), risk)


def test_nested_rounding_distance_does_not_make_receiving_loss_monotone():
    # Exact rational witness; these small finite products are also exactly
    # representable. It is not a neural measurement or an INT4 hardware claim.
    x = (Fraction(3, 8), Fraction(7, 8), Fraction(6))
    steps = (Fraction(1), Fraction(1, 4), Fraction(1, 16))
    reconstructed = [tuple(step * round(value / step) for value in x) for step in steps]
    source_error = [sum((a - b)**2 for a, b in zip(row, x, strict=True)) for row in reconstructed]
    received = [row[0] + 3 * row[1] for row in reconstructed]
    assert source_error == [Fraction(5, 32), Fraction(1, 32), Fraction(0)]
    assert received == [Fraction(3), Fraction(7, 2), Fraction(3)]
    assert [(value - 3)**2 for value in received] == [0, Fraction(1, 4), 0]
