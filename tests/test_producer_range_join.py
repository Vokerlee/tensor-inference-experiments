"""Producer-order laziness, receiver tails, negative exponents and direct codes."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from producer_range_join import join_panels
from shared_zero_cohorts import quantize as direct


@pytest.mark.parametrize("bits", (2, 4, 6, 8))
@pytest.mark.parametrize("channels", (128, 384, 768))
def test_join_matches_independent_unrounded_fp32_queries_with_tail(bits, channels):
    x = torch.randn(7, channels, generator=torch.Generator().manual_seed(251)) * 0.0001
    x[0] = 0
    x[1, :128] = 0
    seen = []

    def panels():
        for start in range(0, channels, 128):
            seen.append(start)
            yield x[:, start : start + 128]

    groups = join_panels(panels(), rows=7, channels=channels, bits=bits)
    first = next(groups)
    assert len(seen) == min(channels // 128, 2)
    result = [first, *groups]
    actual = torch.cat([g.codes for g in result], dim=-1).numpy()
    exponent = torch.cat([g.exponents for g in result], dim=-1).numpy()
    padded = np.pad(x.numpy(), ((0, 0), (0, (-channels) % 256)))
    expected, expected_exp = direct(padded, bits)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(exponent, expected_exp)
    assert sum(g.source_carrier_bytes for g in result) == 7 * (
        channels + channels // 8 + channels // 128 * 4
    )
    assert sum(g.valid_byte_slot_output_bytes for g in result) == 7 * (
        channels + ((channels + 255) // 256) * 2
    )


def test_nearer_future_grid_is_known_only_after_second_panel():
    first = torch.zeros(1, 128)
    first[0, 0], first[0, -1] = 1.25, 127
    second = torch.full((1, 128), 254.0)
    result = list(join_panels([first, second], rows=1, channels=256))[0]
    assert result.exponents.item() == 1 and result.codes[0, 0].item() == 1
    assert torch.round(torch.round(first[0, 0]) / 2).item() == 0


def test_stream_length_and_fp32_contract_are_checked():
    panel = torch.ones(1, 128)
    with pytest.raises(ValueError, match="missing"):
        list(join_panels([panel], rows=1, channels=256))
    with pytest.raises(ValueError, match="extra"):
        list(join_panels([panel, panel], rows=1, channels=128))
    with pytest.raises(ValueError, match="FP32"):
        list(join_panels([panel.bfloat16()], rows=1, channels=128))
