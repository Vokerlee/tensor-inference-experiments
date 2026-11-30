"""Independent direct convolution and fixed-K counterexamples to MAC ranking."""

from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from replicated_convolution_reference import convolution, issue_counts


@pytest.mark.parametrize("shape", [(1, 1, 1, 1), (2, 5, 3, 7), (1, 32, 4, 5)])
def test_original_source_transform_matches_independent_nearest_then_convolution(shape):
    generator = torch.Generator().manual_seed(773)
    source = torch.randint(-7, 8, shape, generator=generator).double()
    weight = torch.randint(-7, 8, (3, shape[1], 3, 3), generator=generator).double()
    bias = torch.tensor([1., -2., 3.], dtype=torch.float64)
    actual = convolution(source, weight, bias)
    expanded = source.repeat_interleave(2, -2).repeat_interleave(2, -1)
    expected = functional.conv2d(expanded, weight, bias, padding=1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_floating_values_match_direct_with_explicit_reference_tolerance():
    generator = torch.Generator().manual_seed(787)
    source = torch.randn(1, 13, 5, 7, generator=generator).double()
    weight = torch.randn(9, 13, 3, 3, generator=generator).double()
    actual = convolution(source, weight)
    expected = functional.conv2d(functional.interpolate(source, scale_factor=2, mode="nearest"),
                                 weight, padding=1)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


def test_physical_reduction_width_reverses_the_preferred_path():
    bf16 = issue_counts(128, 512, 1, 128)
    int8 = issue_counts(128, 512, 1, 256)
    assert bf16["phase_folded_vectors"] == 64
    assert bf16["support_f2_vectors"] == 36
    assert int8["phase_folded_vectors"] == 32
    assert int8["support_f2_vectors"] == 36
    assert bf16["f2_with_structural_plane_elision_vectors"] == bf16["support_f2_vectors"]


def test_output_channel_tails_cannot_be_packed_across_different_phase_patches():
    counts = issue_counts(256, 3, 1, 256)
    assert counts["phase_folded_vectors"] == 16
    assert counts["support_f2_vectors"] == 9
