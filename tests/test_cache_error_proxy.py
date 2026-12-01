"""Input-relative proxy bounds must hold against the original BF16 values."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cache_error_proxy import candidates, select


@pytest.mark.parametrize('norm', ['l2', 'linf'])
@pytest.mark.parametrize('group', [16, 128, 256])
def test_original_value_error_and_selected_candidates_obey_the_stated_local_bound(norm, group):
    torch.manual_seed(883137)
    values = torch.randn(100, group).bfloat16()
    values[0] = 0
    values[1] = 1
    values[2, 1:] *= .001
    choices = candidates(values, widths=(2, 3, 4, 6, 8), norm=norm)
    measure = (lambda x: torch.linalg.vector_norm(x, dim=-1)) if norm == 'l2' else (lambda x: x.abs().amax(-1))
    denominator = measure(values.double())
    for choice in choices:
        actual = measure(choice.values - values.double()) / denominator.clamp_min(1e-300)
        assert torch.all(actual <= choice.relative_bound + 1e-12)
    for tolerance in (0, .02, .05, .1, .2):
        bits, approximation, bound = select(values, choices, tolerance)
        actual = measure(approximation - values.double()) / denominator.clamp_min(1e-300)
        assert torch.all(actual <= bound + 1e-12)
        assert torch.all(bound <= tolerance)
        if tolerance == 0:
            assert torch.equal(approximation, values.double())
        assert bits[0] == 2


def test_bf16_upper_endpoint_uses_source9_instead_of_an_invalid_approximate_header():
    values = torch.full((2, 128), torch.finfo(torch.bfloat16).max, dtype=torch.bfloat16)
    bits, approximation, _ = select(values, candidates(values), 1.)
    assert bits.tolist() == [9, 9]
    assert torch.equal(approximation, values.double())


def test_invalid_policy_arguments_are_rejected():
    values = torch.ones(3, 128, dtype=torch.bfloat16)
    choices = candidates(values)
    for tolerance in (-1, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            select(values, choices, tolerance)
    with pytest.raises(ValueError):
        candidates(values, widths=(4.5,))
