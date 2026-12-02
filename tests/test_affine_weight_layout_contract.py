"""Static packing must quantize exactly the weights consumed in decoder runs."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_affine_weight_packing import decoder_temporal_values
from probe_temporal_weight_guard import quantized_weights
from temporal_convolution import prepare


@pytest.mark.parametrize("bits", [7, 8])
def test_static_layout_matches_bf16_decoder_tap_major_codes_and_scales(bits):
    generator = torch.Generator().manual_seed(60700)
    values = torch.randn(129, 32, 3, 3, 3, generator=generator)
    codes, exponents = quantized_weights(decoder_temporal_values(values), bits)
    prepared = prepare(
        values.bfloat16(), bits=bits, order="tap-major", algorithm="affine"
    )
    assert torch.equal(
        codes, torch.cat([window.codes for window in prepared.windows], dim=2)
    )
    assert torch.equal(
        exponents, torch.cat([window.exponents for window in prepared.windows], dim=1)
    )
