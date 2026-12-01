"""A stronger raw baseline reuses ranges without changing quantized candidates."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from temporal_source_encoding import SourceReader


def test_shared_raw_ranges_preserve_candidates_but_observe_only_once():
    generator = torch.Generator().manual_seed(1637)
    source = torch.randn(1, 48, 4, 5, 6, generator=generator).bfloat16()
    repeated = SourceReader(source, order="tap-major")
    shared = SourceReader(source, order="tap-major", share_ranges=True)
    args = dict(height=3, width=4, first_frame=0, frames=4, widths=[8, 7, 6])
    positions = torch.arange(12, dtype=torch.int64)
    a, b = repeated.read(positions, **args), shared.read(positions, **args)
    for bits in a:
        for expected, actual in zip(a[bits], b[bits]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for key in ("activation_groups_observed", "source_values_max_observed"):
        assert repeated.statistics[key] == 3 * shared.statistics[key]
    assert repeated.statistics["receiver_raw_groups_quantized"] == shared.statistics["receiver_raw_groups_quantized"]
