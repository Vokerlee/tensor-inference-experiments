"""Exact identities precede floating-point or model comparisons."""

from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rational_winograd import construct, F4_FAMILIES
from winograd_reference import (
    transform_inputs,
    transform_weights,
    inverse_outputs,
    transforms,
)


@pytest.mark.parametrize("tile", [2, 6, 8])
def test_supported_tile_extents_have_exact_convolution_identities(tile):
    points = [0] + [value for k in range(1, tile // 2 + 1) for value in (k, -k)]
    assert construct(tile, points).verify() == tile * 3 * (tile + 2)


@pytest.mark.parametrize("points", F4_FAMILIES.values())
def test_exact_tensor_identity_and_multichannel_spatial_convolution(points):
    exact = construct(4, points)
    assert exact.verify() == 72
    scheme = exact.torch(dtype=torch.float64)
    generator = torch.Generator().manual_seed(60706)
    patches = torch.randn(2, 5, 6, 6, generator=generator, dtype=torch.float64)
    weight = torch.randn(3, 5, 3, 3, generator=generator, dtype=torch.float64)
    actual = inverse_outputs(
        transform_inputs(patches, scheme) @ transform_weights(weight, scheme), scheme
    )
    torch.testing.assert_close(
        actual, functional.conv2d(patches, weight), rtol=2e-11, atol=2e-11
    )


def test_standard_f4_is_identical_to_existing_reference_coefficients():
    scheme = construct(4, F4_FAMILIES["standard"]).torch(dtype=torch.float32)
    reference = transforms(4, dtype=torch.float32)
    for name in ("input", "weight", "output"):
        assert torch.equal(getattr(scheme, name), getattr(reference, name))


def test_dyadic_points_do_not_imply_all_filter_transform_coefficients_are_dyadic():
    metadata = construct(4, F4_FAMILIES["nova-dyadic"]).metadata()
    assert metadata["stages"]["weight"]["other_nonunit_coefficients"] > 0
    assert metadata["exact_identity_entries"] == 72


def test_wrong_inverse_coefficient_is_rejected_exactly():
    scheme = construct(4, F4_FAMILIES["nova-rational"])
    wrong = [list(row) for row in scheme.output]
    wrong[2][1] += Fraction(1, 2**40)
    with pytest.raises(ValueError):
        replace(scheme, output=tuple(tuple(row) for row in wrong)).verify()


@pytest.mark.parametrize("points", [(0, 1, -1, 2, 2), (0, 0.75, -0.75, 1.25, -1.25)])
def test_ambiguous_or_repeated_points_are_rejected(points):
    with pytest.raises(ValueError):
        construct(4, points)
