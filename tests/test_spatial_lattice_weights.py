from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from constrained_winograd_weights import G, containing_steps, round_filters
from spatial_lattice_weights import G2, decode, improve_filters, parity_patterns


def test_congruences_match_every_three_by_three_modulo_four_matrix():
    words = np.arange(4**9, dtype=np.int64)
    count = 0
    for first in range(0, len(words), 16384):
        q = ((words[first : first + 16384, None] // 4 ** np.arange(9)) % 4).reshape(
            -1, 3, 3
        )
        actual = np.all((G2 @ q @ G2.T) % 4 == 0, axis=(1, 2))
        expected = (
            np.all(q.sum(1) % 2 == 0, axis=1)
            & np.all(q.sum(2) % 2 == 0, axis=1)
            & (q.sum((1, 2)) % 4 == 0)
        )
        np.testing.assert_array_equal(actual, expected)
        count += int(actual.sum())
    assert count == 4096 and len(parity_patterns()) == 16


def test_unbounded_coset_minimum_matches_independent_small_box_enumeration():
    targets = (
        np.random.default_rng(42).integers(-7, 8, size=(9, 3, 3)).astype(np.float64) / 8
    )
    actual = decode(targets)
    minimum = np.full(len(targets), np.inf)
    for first in range(0, 5**9, 16384):
        words = np.arange(first, min(first + 16384, 5**9), dtype=np.int64)
        q = ((words[:, None] // 5 ** np.arange(9)) % 5 - 2).reshape(-1, 3, 3)
        allowed = (
            np.all(q.sum(1) % 2 == 0, axis=1)
            & np.all(q.sum(2) % 2 == 0, axis=1)
            & (q.sum((1, 2)) % 4 == 0)
        )
        q = q[allowed]
        if len(q):
            minimum = np.minimum(
                minimum, np.sum((q[:, None] - targets) ** 2, axis=(2, 3)).min(0)
            )
    assert actual.valid.all() and np.abs(actual.spatial).max() <= 2
    np.testing.assert_array_equal(actual.squared_errors, minimum)


def test_bounded_candidates_preserve_codes_and_never_worsen_the_fallback():
    weights = np.random.default_rng(9).normal(size=(127, 3, 3)).astype(np.float32)
    steps = containing_steps(np.abs(G @ weights.astype(np.float64) @ G.T).max((1, 2)))
    old = round_filters(weights, steps)
    new = improve_filters(weights, steps, fallback=old)
    assert new.statistics["strictly_improved_filters"] > 0
    assert (
        new.statistics["final_normalized_sse"]
        <= new.statistics["original_normalized_sse"]
    )
    np.testing.assert_array_equal(G @ new.spatial @ G.T, new.transformed)
    assert np.abs(new.transformed.astype(np.int16)).max() <= 127


def test_no_bounded_family_is_explicit_and_zero_ties_are_stable():
    assert not decode(np.full((1, 3, 3), 100.0, np.float64), limit=1).valid[0]
    zero = decode(np.zeros((2, 3, 3), np.float64), limit=127)
    assert zero.valid.all() and not zero.spatial.any() and not zero.squared_errors.any()
    with pytest.raises(ValueError):
        decode(np.full((1, 3, 3), np.inf))
