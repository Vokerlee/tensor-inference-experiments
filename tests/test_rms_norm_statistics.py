"""Check conservative RMS budgets at normal, zero and invalid boundaries."""

from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rms_norm_statistics import (
    RowSquaredNormLower,
    lower_coefficient,
    normal_square_domain,
)


def test_coefficient_is_strictly_below_exact_dyadic_at_all_supported_widths():
    for power in range(24):
        n = 1 << power
        exact = Fraction(n * ((1 << 24) - n - 2), 1 << 24)
        assert 0 < Fraction(lower_coefficient(n)) < exact


@pytest.mark.parametrize("n", [1, 2, 128, 4096])
def test_actual_bf16_squared_means_produce_lower_budgets(n):
    generator = torch.Generator().manual_seed(59371 + n)
    source = (torch.randn(3, 5, n, generator=generator) * 7).bfloat16().float()
    squared = source.square()
    mean = squared.mean(dim=-1)
    domain = normal_square_domain(source, squared)
    statistic = RowSquaredNormLower.from_mean(mean, domain, n)
    reference = source.double().square().sum(dim=-1)
    assert statistic.valid.all()
    assert (statistic.lower.double() <= reference).all()
    assert torch.allclose(statistic.lower.double(), reference, rtol=0.001)
    flat = statistic.flatten()
    assert torch.equal(flat.rows(2, 7).mean, mean.reshape(-1)[2:7])


def test_zero_nan_infinity_underflow_and_sum_overflow_are_explicit():
    source = torch.tensor(
        [
            [0, 0],
            [1, 2],
            [float("nan"), 0],
            [float("inf"), 0],
            [2**-80, 0],
            [2**63, 2**63],
        ],
        dtype=torch.bfloat16,
    ).float()
    squares = source.square()
    domain = normal_square_domain(source, squares)
    statistic = RowSquaredNormLower.from_mean(squares.mean(-1), domain, 2)
    assert statistic.valid.tolist() == [True, True, False, False, False, True]
    # Both squares and their sum are below FP32 overflow for this last row.
    assert statistic.lower[-1] > 0
    assert statistic.lower[0] == 0
    assert not statistic.lower[2:5].any()
    overflow = RowSquaredNormLower.from_mean(
        torch.tensor([np.finfo(np.float32).max]), torch.ones(1, dtype=torch.bool), 4096
    )
    assert not overflow.valid.any() and not overflow.lower.any()


def test_negative_or_invalid_mean_cannot_supply_a_budget():
    statistic = RowSquaredNormLower.from_mean(
        torch.tensor([-1.0, float("nan"), float("inf"), 2.0]),
        torch.tensor([True, True, True, False]),
        128,
    )
    assert not statistic.valid.any() and not statistic.lower.any()


@pytest.mark.parametrize("n", [0, -1, 3, True, 1 << 24])
def test_invalid_reduction_widths_are_rejected(n):
    with pytest.raises(ValueError):
        lower_coefficient(n)
