from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from producer_clip_scores import POLICIES, prepare_diagonal, select, sum128, table
from producer_grid import quantize


def test_absmax_exactly_replays_existing_pixel_grid_with_tail():
    values = np.random.default_rng(42).normal(size=(2, 257, 6, 6)).astype(np.float32)
    scores = table(values, np.ones(257, np.float32))
    grid, choice, stats = select(scores, "absmax")
    old = quantize(torch.from_numpy(values), group=128, spatial=1, bits=8)
    np.testing.assert_array_equal(grid.codes.numpy(), old.codes.numpy())
    np.testing.assert_array_equal(grid.exponents.numpy(), old.exponents.numpy())
    assert not choice.any() and stats["logical_score_squares"] == 0


def test_live_weighted_score_can_choose_differently_without_receiving_product():
    values = np.full((1, 128, 6, 6), 0.3, np.float32)
    values[:, 0] = 64
    diagonal = np.ones(128, np.float32)
    diagonal[0] = 0
    scores = table(values, diagonal)
    _, unweighted, _ = select(scores, "source-sse")
    _, weighted, stats = select(scores, "weight-diagonal-sse")
    assert (unweighted == 1).all() and (weighted == 2).all()
    assert stats["logical_weight_multiplications"] == values.size * 3
    assert stats["prepared_channel_metadata_bytes"] == 512


def test_zero_weights_and_zero_source_ties_prefer_absmax():
    for values in (
        np.zeros((1, 129, 6, 6), np.float32),
        np.full((1, 129, 6, 6), 0.3, np.float32),
    ):
        scores = table(values, np.zeros(129, np.float32))
        _, choices, _ = select(scores, "weight-diagonal-sse")
        assert not choices.any()
        for policy in POLICIES:
            grid, _, _ = select(scores, policy)
            assert np.isfinite(grid.reconstructed().numpy()).all()


def test_balanced_tree_is_defined_and_diagonal_has_channel_axis():
    values = np.arange(128, dtype=np.float32).reshape(1, 1, 128, 1, 1)
    assert sum128(values).item() == sum(range(128))
    weights = np.ones((3, 129, 3, 3), np.float32)
    np.testing.assert_array_equal(
        prepare_diagonal(weights), np.full(129, 27, np.float32)
    )


def test_reject_unsafe_score_and_incorrect_diagonal():
    values = np.full((1, 128, 6, 6), np.finfo(np.float32).max, np.float32)
    with pytest.raises(ValueError):
        table(values, np.ones(128, np.float32))
    with pytest.raises(ValueError):
        table(np.zeros((1, 128, 6, 6), np.float32), -np.ones(128, np.float32))
