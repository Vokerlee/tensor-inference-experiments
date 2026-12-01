"""Guard-only screening must match the existing numerical temporal primitive."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exact_temporal_winograd import evaluate, prepare
from temporal_source_screen import conditional_work, inspect_source


def test_screen_matches_numeric_guard_with_mixed_frame_scales():
    generator = torch.Generator().manual_seed(1529)
    codes = torch.randint(-31, 32, (4, 7, 512), dtype=torch.int8, generator=generator)
    exponents = torch.randint(-1, 2, (4, 7, 2), dtype=torch.int32, generator=generator)
    weight = torch.randint(-20, 21, (3, 512, 3), dtype=torch.int8, generator=generator)
    prepared = prepare(weight, torch.zeros(2, 3, dtype=torch.int32))
    eligible, _, _ = inspect_source(codes, exponents)
    _, stats = evaluate(codes, exponents, prepared)
    expected = (eligible & prepared.eligible).sum(0).tolist()
    assert stats["fast_rows_per_group"] == expected


def test_causal_prefix_uses_three_direct_products_instead_of_four_fast_ones():
    codes = torch.zeros(4, 1, 256, dtype=torch.int8)
    codes[2] = 2
    codes[3] = 3
    eligible, direct, fast = inspect_source(codes, torch.zeros(4, 1, 1, dtype=torch.int32))
    assert eligible.all() and int(direct) == 3 and int(fast) == 4
    result = conditional_work(eligible, direct, fast, torch.ones(1, 1, dtype=torch.bool))
    assert result["conditional_partial_vectors"] == 3
    assert result["profitable_row_k_n_groups"] == 0


def test_constant_temporal_source_elides_three_transform_planes():
    codes = torch.full((4, 1, 256), 20, dtype=torch.int8)
    eligible, direct, fast = inspect_source(codes, torch.zeros(4, 1, 1, dtype=torch.int32))
    assert eligible.all() and int(direct) == 6 and int(fast) == 1
    result = conditional_work(eligible, direct, fast, torch.ones(1, 2, dtype=torch.bool))
    assert result["saved_partial_vectors"] == 10
