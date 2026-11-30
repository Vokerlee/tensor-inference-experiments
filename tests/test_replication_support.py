"""Producer replication identities and a shifted-cell counterexample."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_replication_support import examples, probe
from producer_grid import quantize


@pytest.mark.parametrize("spatial,origin", [(2, 0), (4, 0), (4, -2), (8, -4)])
@pytest.mark.parametrize("bits", [4, 8])
def test_even_cells_and_origins_preserve_the_seven_zero_planes(spatial, origin, bits):
    stats, _ = probe(examples()["gaussian"], spatial=spatial, origin=origin, bits=bits)
    assert stats["maximum_copy_disagreement"] == 0
    assert stats["lost_structural_zero_groups_float"] == 0
    assert stats["lost_structural_zero_groups_encoded"] == 0


def test_aligned_quantization_commutes_with_expansion_including_boundaries():
    base = examples()["gaussian"]
    source = base.repeat_interleave(2, -2).repeat_interleave(2, -1)
    before = quantize(base, spatial=2, origin=-1).reconstructed()
    expected = before.repeat_interleave(2, -2).repeat_interleave(2, -1)
    actual = quantize(source, spatial=4, origin=-2).reconstructed()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_shift_can_reduce_zero_group_count_even_with_wide_working_arithmetic():
    base = examples()["explicit"]
    regular, _ = probe(base)
    shifted, _ = probe(base, origin=-1)
    assert regular["changed_source_values"] == 0
    assert regular["all_zero_groups_encoded"] == 112
    assert shifted["changed_source_values"] == 224
    assert shifted["all_zero_groups_encoded"] == 92
    assert shifted["maximum_copy_disagreement"] == .25
    assert shifted["source_values_changed_by_alignment"] == 0
