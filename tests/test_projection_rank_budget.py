"""Exact witnesses distinguish useful information from a weak trace bound."""

from fractions import Fraction as F
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from projection_rank_budget import affine_fit, spectral_rank_budget


def test_source_optimal_decoder_can_harm_the_receiving_output():
    # Unit-step RNE produces the fixed codes below, with no tie or clipping.
    source, codes = [F(1, 4), F(1), F(2)], [0, 1, 2]
    assert [round(v) for v in source] == codes
    a, b, residual = affine_fit(source, codes)
    assert (a, b) == (F(7, 8), F(5, 24))
    assert sum(v*v for v in residual) == F(1, 96) < F(1, 16)
    assert sum(residual) == sum(v*q for v, q in zip(residual, codes, strict=True)) == 0
    # Receiver [0,1,0] was exact before fitting, and now has error -1/12.
    assert source[1] == codes[1] and residual[1] == -F(1, 12)


def test_projection_radius_is_attained_in_the_relaxed_moment_class():
    _, _, residual = affine_fit([F(1, 4), 1, 2], [0, 1, 2])
    # Same receiver [0,1,0]: S=1, p=1, qbar=1, V=2, d=1.
    remaining_row_energy = F(1) - F(1, 3) - (F(1)-1)**2 / 2
    radius_squared = remaining_row_energy * sum(v*v for v in residual)
    assert radius_squared == residual[1]**2 == F(1, 144)


def test_rank_budget_includes_strict_thresholds_and_zero_operator():
    equal = spectral_rank_budget([1]*8)
    assert equal['rank2_tail_to_spectral'] == '6'
    assert equal['minimum_rank_for_strict_trace_improvement'] == 8
    anisotropic = spectral_rank_budget([9, 8, 2])
    assert anisotropic['minimum_rank_for_strict_trace_improvement'] == 2
    assert anisotropic['rank2_strict_improvement_possible']
    assert spectral_rank_budget([0, 0])['minimum_rank_for_strict_trace_improvement'] is None
    for invalid in ([], [-1], [1, -F(1, 100)]):
        with pytest.raises(ValueError):
            spectral_rank_budget(invalid)


def test_complete_rational_directions_obey_rank_one_trace_limit():
    eigenvalues = [F(7), F(3), F(1)]
    total = sum(eigenvalues)
    checked = 0
    for i in range(-2, 3):
        for j in range(-2, 3):
            for k in range(-2, 3):
                if not (i or j or k):
                    continue
                squared = i*i+j*j+k*k
                removed = sum(v*t*t for v, t in zip(eigenvalues, (i,j,k), strict=True)) / squared
                assert total-removed >= total-eigenvalues[0]
                checked += 1
    assert checked == 124


def test_constant_codes_use_the_mean_only():
    a, b, residual = affine_fit([0, 1, 2], [3, 3, 3])
    assert a == 0 and b == 1 and residual == [-1, 0, 1]
    with pytest.raises(ValueError):
        affine_fit([1], [])
