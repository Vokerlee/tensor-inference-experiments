"""The reconstructed46-product control must preserve the full2D filter."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from symbolic_fourier_46 import sfc4_46


def test_hermitian_control_checks_all_exact_two_dimensional_coefficients():
    form = sfc4_46()
    assert (form.products, form.extent, form.kernel_size, form.tile) == (46, 6, 3, 4)
    assert form.verify() == 5184
    broken = form.kernel.copy()
    broken[43, 1] += 1
    with pytest.raises(ValueError, match="identity"):
        replace(form, kernel=broken).verify()


def test_all_output_positions_match_spatial_convolution_in_fp64():
    generator = torch.Generator().manual_seed(46122)
    patches = torch.randn(3, 5, 6, 6, generator=generator, dtype=torch.float64)
    weights = torch.randn(7, 5, 3, 3, generator=generator, dtype=torch.float64)
    b, g, a = sfc4_46().torch(dtype=torch.float64)
    source = torch.einsum("mci,pi->pmc", patches.flatten(2), b)
    receiver = torch.einsum("nck,pk->pcn", weights.flatten(2), g)
    actual = torch.einsum("pmn,po->mno", source @ receiver, a).reshape(3, 7, 4, 4)
    torch.testing.assert_close(
        actual, functional.conv2d(patches, weights), rtol=3e-12, atol=3e-12
    )
