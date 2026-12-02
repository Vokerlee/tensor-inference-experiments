"""Ordered independent replay, N-panel tails and malformed encoding rejection."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from encoded_product_replay import partials, replay


def inputs(block=128):
    rng = np.random.default_rng(7470)
    q = rng.integers(-5, 6, (2, 3, 2, block), dtype=np.int8)
    w = rng.integers(-5, 6, (2, 2 * block, 129), dtype=np.int8)
    s = np.ldexp(np.ones((2, 3, 2), np.float32), rng.integers(-3, 4, (2, 3, 2)))
    t = np.ldexp(np.ones((2, 2, 129), np.float32), rng.integers(-3, 4, (2, 2, 129)))
    return q, s, w, t


@pytest.mark.parametrize("block", [128, 256])
def test_panels_and_ordered_scales_match_independent_scalar_integer_sums(block):
    q, s, w, t = inputs(block)
    result, work, lhs, rhs = replay(q, s, w, t)
    for p in range(2):
        for row in range(3):
            for n in (0, 127, 128):
                expected = None
                for g in range(2):
                    integer = sum(
                        int(a) * int(b)
                        for a, b in zip(
                            q[p, row, g], w[p, g * block : (g + 1) * block, n]
                        )
                    )
                    value = np.float32(np.float32(integer) * s[p, row, g]) * t[p, g, n]
                    expected = (
                        value if expected is None else np.float32(expected + value)
                    )
                assert result[p, row, n] == expected
    assert work["integer_dot_values"] == 2 * 3 * 2 * 129
    assert (
        work["integer_partial_vectors"] == work["conditional_zero_gated_vectors"] == 24
    )
    assert lhs.all() and rhs.all()
    assert [(g, a, b) for g, a, b, _, _ in partials(q, s, w, t)] == [
        (0, 0, 128),
        (0, 128, 129),
        (1, 0, 128),
        (1, 128, 129),
    ]


def test_zero_codes_retain_dense_geometry_but_have_no_conditional_requests():
    q, s, w, t = inputs()
    q.fill(0)
    result, work, _, _ = replay(q, s, w, t)
    assert not result.any() and work["conditional_zero_gated_vectors"] == 0
    assert work["integer_partial_vectors"] == 24


def test_invalid_codes_scales_and_overflow_are_rejected():
    for mutation in ("code", "scale", "shape", "overflow"):
        q, s, w, t = inputs()
        if mutation == "code":
            q[0, 0, 0, 0] = -128
        elif mutation == "scale":
            s[0, 0, 0] = 0
        elif mutation == "shape":
            w = w[:, :255]
        else:
            s.fill(np.finfo(np.float32).max)
            t.fill(np.finfo(np.float32).max)
        with pytest.raises(ValueError):
            replay(q, s, w, t)
