"""Flat controls must count all real planes and preserve constant filters."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bilinear_filter_reference import evaluate
from symbolic_fourier_46 import sfc4_46


@pytest.mark.parametrize("format", ["linear", "pot", "bf16"])
def test_46_products_use_actual_partial_k_and_n_windows(format):
    patches = torch.ones(2, 257, 6, 6)
    weights = torch.ones(129, 257, 3, 3)
    output, work = evaluate(patches, weights, sfc4_46(), format=format)
    torch.testing.assert_close(
        output, torch.full((2, 129, 4, 4), 9 * 257.0), rtol=3e-5, atol=0.01
    )
    block = 128 if format == "bf16" else 256
    groups = (257 + block - 1) // block
    assert work["input_vectors"] == 46 * 2 * groups * 2
    assert work["weight_payload_bytes"] == 46 * groups * block * 129 * (
        2 if format == "bf16" else 1
    )
    assert work["real_products"] == 46
    if format != "bf16":
        assert work["activation_scale_logical_bits"] == 46 * 2 * groups * (
            16 if format == "pot" else 32
        )


def test_invalid_source_extent_cannot_silently_change_filter():
    with pytest.raises(ValueError):
        evaluate(torch.ones(1, 2, 5, 6), torch.ones(3, 2, 3, 3), sfc4_46())
