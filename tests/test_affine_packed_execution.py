"""A different output permutation per K must preserve final output bytes."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_packed_execution import evaluate, prepare
from affine_temporal_execution import (
    evaluate as evaluate_plain,
    prepare as prepare_plain,
)
from affine_weight_packing import column_eligibility, optimal_union_order


@pytest.mark.parametrize("columns", [48, 129, 256])
@pytest.mark.parametrize("block", [128, 256])
def test_scatter_before_ordered_k_accumulation_matches_direct_output(columns, block):
    generator = torch.Generator().manual_seed(60701 + columns)
    weights = torch.randint(
        0, 128, (3, block * 3, columns), generator=generator, dtype=torch.int8
    )
    weights[:, :block, : min(columns, 128)] = 127
    scales = torch.randint(-6, 2, (3, columns), generator=generator, dtype=torch.int32)
    source = torch.randint(
        0, 128, (4, 3, block * 3), generator=generator, dtype=torch.int8
    )
    exponents = torch.zeros(4, 3, 3, dtype=torch.int32)
    flags = column_eligibility(weights.numpy(), block)
    mapping = optimal_union_order(flags)
    # Deliberately use a different within-bank order for every K group.
    for group in range(len(mapping)):
        mapping[group] = np.roll(mapping[group], group, axis=0)
    packed = prepare(weights, scales, mapping, block)
    actual, stats = evaluate(source, exponents, packed)
    expected = []
    for first in range(0, columns, 128):
        window = prepare_plain(
            weights[:, :, first : first + 128], scales[:, first : first + 128], block
        )
        output, _ = evaluate_plain(
            source, exponents, window, force_direct=True, epilogue="int32"
        )
        expected.append(output)
    expected = torch.cat(expected, dim=2)
    assert actual.numpy().tobytes() == expected.numpy().tobytes()
    assert stats["scattered_partial_values"] == 3 * 3 * 2 * columns
    assert stats["cross_k_fp32_add_values"] == 2 * 3 * 2 * columns
    assert stats["source_plan_row_k_groups"] == 9


def test_cross_bank_map_is_rejected():
    codes = torch.ones(3, 256, 129, dtype=torch.int8)
    exponents = torch.zeros(1, 129, dtype=torch.int32)
    mapping = np.arange(256).reshape(1, 2, 128)
    mapping[0, 0, [0, 1]] = mapping[0, 0, [1, 0]]
    with pytest.raises(ValueError, match="bank assignment"):
        prepare(codes, exponents, mapping)
