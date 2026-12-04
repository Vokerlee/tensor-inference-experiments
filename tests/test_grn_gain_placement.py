"""Independent integer dots, tails, retained masks and fixed offset placement."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from grn_gain_placement import operands, receive, restore, source, weight
from spatial_grn_replay import spatial


@pytest.mark.parametrize("placement", ("activation", "weight"))
@pytest.mark.parametrize("case", ("raw5", "raw8", "basis8", "basis-joint-t4"))
def test_actual_integer_path_against_int64_dots_with_k257_and_real_edges(
    case, placement
):
    torch.set_num_threads(2)
    rng = np.random.default_rng(20261204)
    x = rng.normal(size=(1, 5, 6, 257)).astype(np.float32)
    modes = np.full((1, 16), 8, np.uint8)
    modes[0, 1:5] = [0, 4, 6, 0]
    encoded = source(x, case, modes if "joint" in case else None)
    gain = rng.uniform(-2, 2, 257).astype(np.float32)
    gain[0] = 0
    w = weight(rng.normal(size=(3, 257)).astype(np.float32))
    selected = weight(w.values * gain) if placement == "weight" else w
    a, e = operands(encoded, gain, placement)
    offset = np.array([3, -2, 0.125], np.float32)
    expected = np.zeros((30, 3), np.float32)
    for g in range(2):
        dot = a[:, g].astype(np.int64) @ selected.codes[:, g].astype(np.int64).T
        expected += np.ldexp(
            dot.astype(np.float32) * selected.steps[:, g], e[:, g, None]
        )
    expected[~encoded.active] = 0
    expected = expected.reshape(1, 5, 6, 3)
    if encoded.transformed:
        expected = spatial(expected, inverse=True)
    expected += offset
    actual = receive(encoded, a, e, selected.integer(), offset)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    if placement == "weight":
        assert a is encoded.codes and e is encoded.exponents
    assert np.all(encoded.codes[..., 1, 1:] == 0)
    np.testing.assert_array_equal(
        restore(encoded.codes, encoded.exponents, x.shape), encoded.values()
    )
    edge_width = 5 if case == "raw5" else 8
    assert np.all(encoded.widths.reshape(5, 6)[4] == edge_width)


def test_affine_offset_uses_original_weight_not_modulated_weight():
    rng = np.random.default_rng(98)
    x = rng.normal(size=(1, 4, 4, 3))
    a = np.array([2.0, -0.5, 0.0])
    b = np.array([1.0, -2.0, 3.0])
    w = rng.normal(size=(3, 2))
    bias = np.array([0.75, -1.0])
    expected = (x * a + b) @ w + bias
    moved = spatial(spatial(x) @ (a[:, None] * w), inverse=True) + b @ w + bias
    np.testing.assert_allclose(moved, expected, rtol=1e-14, atol=1e-14)
    wrong = (
        spatial(spatial(x) @ (a[:, None] * w), inverse=True)
        + b @ (a[:, None] * w)
        + bias
    )
    assert np.max(np.abs(wrong - expected)) > 1


def test_rejects_unprotected_ll_or_invalid_placement():
    x = np.ones((1, 4, 4, 2), np.float32)
    with pytest.raises(ValueError, match="protected LL"):
        source(x, "basis-joint-t4", np.zeros((1, 16), np.uint8))
    with pytest.raises(ValueError, match="placement"):
        operands(source(x, "raw8"), np.ones(2, np.float32), "unknown")
