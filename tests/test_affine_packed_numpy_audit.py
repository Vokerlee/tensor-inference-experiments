"""Independent integer-dot/FP32 audit checks packed execution and corruption."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from affine_packed_execution import evaluate, prepare
from affine_packed_numpy_audit import direct_output, work, audit_map
from affine_weight_packing import column_eligibility, optimal_union_order


@pytest.mark.parametrize("columns", [48, 129, 256])
def test_independent_products_and_every_count_match_actual_execution(columns):
    generator = torch.Generator().manual_seed(60701)
    source = torch.randint(0, 128, (4, 3, 512), generator=generator, dtype=torch.int8)
    exponent = torch.zeros(4, 3, 2, dtype=torch.int32)
    weights = torch.randint(
        64, 128, (3, 512, columns), generator=generator, dtype=torch.int8
    )
    weight_exponent = torch.zeros(2, columns, dtype=torch.int32)
    mapping = optimal_union_order(column_eligibility(weights.numpy()))
    prepared = prepare(weights, weight_exponent, mapping)
    result, stats = evaluate(source, exponent, prepared)
    expected = direct_output(
        source.numpy(), exponent.numpy(), weights.numpy(), weight_exponent.numpy()
    )
    assert result.numpy().tobytes() == expected.tobytes()
    counts = work(source.numpy(), exponent.numpy(), weights.numpy(), mapping)
    for key, value in counts.items():
        assert stats[key] == value, key
    audit_map(mapping, columns, optimal=True, weights=weights.numpy())


def test_repeated_output_address_is_rejected():
    mapping = np.zeros((1, 2, 128), dtype=np.int64)
    with pytest.raises(ValueError):
        audit_map(mapping, 129)
