from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_spatial_lattice_weights import (
    G2,
    kernel_cost,
    nearest_cost,
    patterns,
    rational_target,
)


def test_exact_costs_handle_nonbinary_step_and_valid_integer_filters():
    q = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 0]], np.int64)
    assert nearest_cost(list(q.ravel()), 1) == 0
    assert nearest_cost([1] + [0] * 8, 1) == 1
    w = np.arange(9, dtype=np.float32).reshape(3, 3) / 16
    step = np.float32(0.3)
    n, d = rational_target(w, step)
    expected = sum(
        (Fraction(float(x)) / Fraction(float(step)) - int(y)) ** 2
        for x, y in zip(w.ravel(), q.ravel())
    )
    assert Fraction(kernel_cost(n, d, q), d * d) == expected
    assert len(set(patterns())) == 16


def test_exact_lower_bound_matches_independent_integer_box_search():
    target = np.random.default_rng(16).integers(-7, 8, size=(3, 9))
    best = np.full(3, np.iinfo(np.int64).max, np.int64)
    for first in range(0, 5**9, 16384):
        words = np.arange(first, min(first + 16384, 5**9), dtype=np.int64)
        q = ((words[:, None] // 5 ** np.arange(9)) % 5 - 2).reshape(-1, 3, 3)
        q = q[np.all((G2 @ q @ G2.T) % 4 == 0, axis=(1, 2))]
        if len(q):
            best = np.minimum(
                best,
                np.sum((target[None] - 8 * q.reshape(-1, 1, 9)) ** 2, axis=2).min(0),
            )
    assert [nearest_cost(list(t), 8) for t in target] == list(best)
