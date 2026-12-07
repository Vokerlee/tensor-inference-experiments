from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from streaming_late_inverse import Geometry, LateInverse
from winograd_column_scatter import ColumnScatter


@pytest.mark.parametrize("groups", [1, 2, 4])
def test_wide_exponent_products_match_current_fp32_graph_bitwise(groups):
    rng = np.random.default_rng(42)
    products = np.ldexp(
        rng.normal(size=(groups, 16, 8, 128)).astype(np.float32),
        rng.integers(-20, 21, size=(groups, 16, 8, 128)),
    )
    collector = LateInverse(Geometry(groups, 8, 4096))
    collector.consume(
        lambda row, col, group, target: np.copyto(
            target, products[group, row * 4 + col]
        )
    )
    summed = products[0].copy()
    for group in range(1, groups):
        np.add(summed, products[group], out=summed)
    reference = ColumnScatter(groups=1, windows=8, outputs=128)
    for col in range(4):
        reference.push(0, col, summed[np.arange(4) * 4 + col])
    result = collector.finish()
    np.testing.assert_array_equal(
        result.view(np.uint32), reference.finish().view(np.uint32)
    )
    assert np.shares_memory(result, collector.storage) and not result.flags.writeable
    record = collector.summary()
    assert record["provider_calls"] == 16 * groups
    assert record["k_fp32_additions"] == 16 * (groups - 1) * 8 * 128
    assert record["inverse_fp32_additions"] == 24 * 8 * 128
    assert record["result_reserved_bytes"] == 8 * 8 * 128 * 4 + 4096


def test_budget_counts_provider_scratch_and_no_hidden_full_output_copy():
    size = 8 * 8 * 128 * 4
    assert (
        Geometry(2, 8, 4096, result_budget_bytes=size + 4096).reserved_bytes
        == size + 4096
    )
    with pytest.raises(ValueError, match="budget"):
        Geometry(2, 8, 4096, result_budget_bytes=size)
    for windows in (0, 3, -4):
        with pytest.raises(ValueError):
            Geometry(2, windows, 4096)


def test_incomplete_or_failed_provider_cannot_be_silently_finished_or_retried():
    c = LateInverse(Geometry(2, 4, 0))
    with pytest.raises(ValueError, match="complete"):
        c.finish()
    with pytest.raises(ValueError, match="fill"):
        c.consume(lambda row, col, group, target: target.__setitem__(0, 0))
    assert c.summary()["state"] == "failed"
    with pytest.raises(ValueError, match="new"):
        c.consume(lambda *args: None)


def test_complete_collector_rejects_duplicate_execution():
    c = LateInverse(Geometry(1, 4, 0))
    c.consume(lambda row, col, group, target: target.fill(0))
    assert not c.finish().any()
    with pytest.raises(ValueError, match="new"):
        c.consume(lambda *args: None)
