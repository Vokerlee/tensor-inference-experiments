"""Published nonminimal bilinear filtering has a distinct source and rank."""

from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from symbolic_fourier import sfc4
from winograd_reference import transform_inputs, transform_weights, inverse_outputs
from winograd_family_candidate import evaluate


def test_published_sfc4_identity_and_matrix_geometry_are_exact():
    scheme = sfc4()
    assert (scheme.tile, scheme.extent, scheme.rank) == (4, 6, 7)
    assert scheme.verify() == 72
    rows = [list(row) for row in scheme.output]
    rows[3][6] += Fraction(1, 2**40)
    with pytest.raises(ValueError):
        replace(scheme, output=tuple(tuple(row) for row in rows)).verify()


def test_fp64_sfc4_matches_spatial_convolution_on_all_output_coordinates():
    generator = torch.Generator().manual_seed(60715)
    patches = torch.randn(3, 5, 6, 6, dtype=torch.float64, generator=generator)
    weights = torch.randn(7, 5, 3, 3, dtype=torch.float64, generator=generator)
    scheme = sfc4().torch(dtype=torch.float64)
    source, receiver = transform_inputs(patches, scheme), transform_weights(
        weights, scheme
    )
    assert source.shape == (49, 3, 5)
    assert receiver.shape == (49, 5, 7)
    actual = inverse_outputs(source @ receiver, scheme)
    torch.testing.assert_close(
        actual, functional.conv2d(patches, weights), rtol=2e-12, atol=2e-12
    )


@pytest.mark.parametrize("format", ["linear", "pot", "bf16"])
def test_partial_physical_windows_count_49_real_planes(format):
    patches = torch.ones(2, 257, 6, 6)
    weights = torch.ones(129, 257, 3, 3)
    scheme = sfc4().torch(dtype=torch.float32)
    output, work = evaluate(patches, weights, scheme, format=format)
    assert output.shape == (2, 129, 4, 4)
    k = 128 if format == "bf16" else 256
    assert work["input_vectors"] == 49 * 2 * ((257 + k - 1) // k) * 2
    assert work["weight_payload_bytes"] == 49 * ((257 + k - 1) // k) * k * 129 * (
        2 if format == "bf16" else 1
    )
