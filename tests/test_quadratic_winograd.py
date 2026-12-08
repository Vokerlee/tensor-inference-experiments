"""Exact rational basis and independent two-dimensional spatial identities."""

from fractions import Fraction
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quadratic_winograd import linear_graph_counts, scheme


def test_all_72_one_dimensional_basis_identities_are_exact():
    maps = scheme("quadratic-f4", dtype=torch.float64)
    for y in range(4):
        for h in range(3):
            for d in range(6):
                value = sum(
                    Fraction(float(maps.output[y, p]))
                    * Fraction(float(maps.weight[p, h]))
                    * Fraction(float(maps.input[p, d]))
                    for p in range(7)
                )
                assert value == int(d == y + h)
    assert maps.rank == 7 and maps.extent == 6 and maps.tile == 4


@pytest.mark.parametrize("channels,outputs", [(1, 1), (3, 7)])
def test_separable_identity_matches_direct_integer_convolution(channels, outputs):
    torch.manual_seed(48)
    x = torch.randint(-3, 4, (2, channels, 6, 6)).double()
    w = torch.randint(-3, 4, (outputs, channels, 3, 3)).double()
    maps = scheme("quadratic-f4", dtype=torch.float64)
    lhs = (maps.input @ x @ maps.input.t()).permute(2, 3, 0, 1).flatten(0, 1)
    rhs = (maps.weight @ w @ maps.weight.t()).permute(2, 3, 1, 0).flatten(0, 1)
    product = (lhs @ rhs).reshape(7, 7, 2, outputs).permute(2, 3, 0, 1)
    result = maps.output @ product @ maps.output.t()
    torch.testing.assert_close(result, torch.nn.functional.conv2d(x, w), rtol=0, atol=0)


def test_graph_counts_do_not_treat_dyadic_constants_as_free():
    q = linear_graph_counts("quadratic-f4")
    c = linear_graph_counts("classic-f4")
    assert q["input_scalar_additions_per_channel_region"] == 195
    assert c["input_scalar_additions_per_channel_region"] == 192
    assert q["inverse_scalar_additions_per_output_region"] == 154
    assert q["inverse_constant_products_per_output_region"] == 0
    assert q["input_constant_products_per_channel_region"] > 0
    with pytest.raises(ValueError):
        scheme("unknown")
