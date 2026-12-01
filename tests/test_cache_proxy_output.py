"""Offline cache-output oracle agrees with replacing the actual old arguments."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from probe_cache_precision_proxy import history_cells, restore_history, outputs, output_change


def test_channel_spatial_layout_roundtrip_and_two_past_tap_error_directions():
    torch.manual_seed(99923)
    source = torch.randn(4, 7, 32 * 9).bfloat16()
    weights = torch.randn(13, 32, 3, 3, 3).bfloat16()
    cells = history_cells(source, 16)
    assert torch.equal(restore_history(cells, 7, 32), source[:2])
    approximation = source[:2].double().round()
    changed = source.double().clone()
    changed[:2] = approximation
    predicted = output_change(source, approximation, weights)
    actual = outputs(changed, weights) - outputs(source, weights)
    torch.testing.assert_close(predicted, actual, rtol=1e-12, atol=1e-12)
