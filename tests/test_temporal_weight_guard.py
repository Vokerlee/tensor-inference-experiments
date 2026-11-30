"""Prepared headroom is distinct from dynamic source eligibility and quality."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exact_temporal_winograd import prepare
from probe_temporal_weight_guard import quantized_weights


def test_common_temporal_scale_tail_and_six_bit_sufficient_guard():
    values = torch.randn(3, 273, 129, generator=torch.Generator().manual_seed(761))
    codes, exponents = quantized_weights(values, 6)
    assert codes.shape == (3, 512, 129)
    assert exponents.shape == (2, 129)
    assert codes.abs().max() <= 31
    assert torch.count_nonzero(codes[:, 273:]) == 0
    for first in (0, 128):
        result = prepare(codes[:, :, first:first + 128], exponents[:, first:first + 128])
        assert result.eligible.all()


@pytest.mark.parametrize("bits,eligible", [(6, True), (7, True), (8, False)])
def test_constant_exact_weights_can_have_different_transform_headroom(bits, eligible):
    values = torch.ones(3, 128, 5)
    codes, exponents = quantized_weights(values, bits, 128)
    restored = torch.ldexp(codes.float(), exponents.repeat_interleave(128, 0)[None])
    torch.testing.assert_close(restored, values, rtol=0, atol=0)
    assert bool(prepare(codes, exponents, 128).eligible.all()) is eligible
