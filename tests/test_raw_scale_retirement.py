"""Whole-word and arithmetic contracts against the existing six-plane inverse."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from inverse_role_plan import plan
from isolated_weight_receiver import IsolatedWeightScatter
from raw_scale_aggregate import RawScaleAggregate
from raw_scale_retirement import RawScaleRetirement


@pytest.mark.parametrize("outputs", [1, 7, 128])
@pytest.mark.parametrize("scales", ["normal", "underflow", "overflow-zero"])
def test_raw_scale_lifetime_matches_old_words_masks_k_groups_and_scale_fallbacks(
    outputs, scales
):
    rng = np.random.default_rng(outputs)
    new = RawScaleRetirement(groups=2, windows=16, outputs=outputs)
    core = RawScaleAggregate(new)
    old = IsolatedWeightScatter(groups=2, windows=16, outputs=outputs)
    total_returns = 0
    for group in range(2):
        products = rng.integers(-4129024, 4129025, (16, 16, outputs), dtype=np.int32)
        active = np.array(
            [[bool(mask & (1 << (i // 4))) for mask in range(16)] for i in range(16)]
        )
        products[~active] = 0
        alpha = np.full((16, 16), np.float32(0.013 + 0.001 * group))
        alpha[4:8] = np.float32(0.031)
        beta = np.full((16, outputs), np.float32(0.0037))
        beta[4:8] = np.float32(0.0071)
        if scales == "underflow":
            alpha[:] = beta[:] = np.float32(2.0**-100)
        elif scales == "overflow-zero":
            alpha[:] = beta[:] = np.float32(2.0**100)
            products[:] = 0  # Active operands may still have cancelling dot products.
        mode, outlier = np.full((4, 16), 2, np.uint8), np.ones((4, 16), int)
        old.begin_group(group, alpha, beta, mode, outlier, active, np.ones(16, bool))
        new.begin_group(group, alpha, beta, mode, outlier, active)
        for j in range(4):
            old.begin_column(group, j)
            core.begin_column(j)
            for i in range(4):
                rows = np.flatnonzero(active[4 * i + j])
                value = products[4 * i + j, rows]
                core.push(i, rows, value)
                old.accept(rows, value, ((f"p{i}", 1),))
            core.finish_column()
            old.finish_column()
            total_returns += sum(len(plan(2, 1, mask)) for mask in range(16))
    np.testing.assert_array_equal(
        new.finish().view(np.uint32), old.finish().view(np.uint32)
    )
    a, b = new.report(), old.report()
    for name in (
        "scalar_scale_multiplies",
        "scalar_scale_product_formations",
        "scale_exception_fallbacks",
        "spatial_scalar_additions",
        "scalar_zero_synthesis",
    ):
        assert a[name] == b[name]
    assert a["fixed_return_vectors"] == total_returns
    assert core.report()["local_ordinary_array_vectors"] > total_returns
    assert (
        a["consumer_spatial_bytes"]
        + a["consumer_raw_scale_cache_bytes"]
        + core.report()["local_prefix_bytes"]
        == b["retained_plane_bytes"]
    )
    local = core.report()
    eligible = 2 * 4 * 2  # Two eligible masks, four columns, two K groups.
    assert local["local_prefix_scalar_reads"] == 2 * eligible * outputs
    assert local["local_prefix_scalar_writes"] == 2 * eligible * outputs
    assert a["cache_scale_scalar_writes"] == eligible * outputs
    assert a["cache_scale_scalar_reads"] == (
        eligible * outputs if scales == "normal" else 0
    )
    assert local["local_bypassed_role_vectors"] == 2 * eligible
    assert a["consumer_raw_scalar_additions"] == 32 * outputs
    assert a["consumer_raw_scalar_negations"] == 80 * outputs
    assert a["consumer_row_scratch_bytes"] == 8 * outputs
    assert local["local_row_scratch_bytes"] == 8 * outputs
    assert a["consumer_scratch_scalar_assignments"] > 0
    if scales != "normal":
        assert a["scale_exception_fallbacks"] > 0


def test_incomplete_stream_and_incompatible_scale_contracts_reject():
    consumer = RawScaleRetirement(groups=1, windows=1, outputs=3)
    core = RawScaleAggregate(consumer)
    with pytest.raises(ValueError):
        consumer.finish()
    alpha, beta = np.ones((16, 1), np.float32), np.ones((16, 3), np.float32)
    mode, outlier, active = (
        np.full((4, 1), 2, np.uint8),
        np.ones((4, 1), int),
        np.ones((16, 1), bool),
    )
    beta[8] = 2
    with pytest.raises(ValueError, match="common operand scales"):
        consumer.begin_group(0, alpha, beta, mode, outlier, active)
    beta[8] = 1
    consumer.begin_group(0, alpha, beta, mode, outlier, active)
    core.begin_column(0)
    with pytest.raises(ValueError):
        core.finish_column()
    with pytest.raises(ValueError):
        core.push(1, np.array([0]), np.zeros((1, 3), np.int32))
    with pytest.raises(ValueError):
        consumer.receive(3, 0, np.zeros(3, np.float32), aggregate=True)
    with pytest.raises(ValueError):
        core.push(0, np.array([], int), np.zeros((0, 3), np.int32))


def test_structurally_live_zero_products_are_not_a_skipping_oracle():
    consumer = RawScaleRetirement(groups=1, windows=2, outputs=3)
    core = RawScaleAggregate(consumer)
    consumer.begin_group(
        0,
        np.ones((16, 2), np.float32),
        np.ones((16, 3), np.float32),
        np.full((4, 2), 2, np.uint8),
        np.ones((4, 2), int),
        np.ones((16, 2), bool),
    )
    for column in range(4):
        core.begin_column(column)
        for coordinate in range(4):
            core.push(coordinate, np.arange(2), np.zeros((2, 3), np.int32))
        core.finish_column()
    assert core.report()["local_ordinary_array_vectors"] == 32
    assert consumer.report()["fixed_return_vectors"] == 24
    np.testing.assert_array_equal(consumer.finish().view(np.uint32), 0)
