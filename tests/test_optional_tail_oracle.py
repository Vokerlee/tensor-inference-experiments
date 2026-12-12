"""Finite optimality anchors, independent brute subsets and SSE lattice cases."""

from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from optional_tail_oracle import BUDGETS, prefix_candidates, select, squared_tiles, units


def test_two_cohort_optimum_matches_all_subsets():
    for deltas in product((-3, 0, 2), repeat=4):
        items = [(0 if i < 2 else 1, 3 if i < 2 else 2, d) for i, d in enumerate(deltas)]
        brute = []
        for mask in range(16):
            chosen = [item for i, item in enumerate(items) if mask & (1 << i)]
            brute.append((sum(x[1] for x in chosen), sum(x[2] for x in chosen), mask))
        for budget in BUDGETS:
            assert select(prefix_candidates(items), 100, budget) == select(brute, 100, budget)


def test_zero_baseline_negative_credit_and_tie():
    assert select(prefix_candidates([(0, 2, -2), (1, 1, 2)]), 0, (0, 1)) == {
        "saved": 3, "delta": 0, "mask": "0x3"}
    items = [(0, 1, 1), (0, 1, 1), (1, 1, 1), (1, 1, 1)]
    assert select(prefix_candidates(items), 100, (1, 100))["mask"] == "0x1"


def test_exact_binary64_squares_and_mapping():
    raw = np.full((2, 8, 256), 0.5, dtype="<f8")
    corrected = raw * 0.5
    exponent, tiles = squared_tiles({"raw": raw, "corrected": corrected})
    assert exponent == -4
    assert tiles["raw"] == [512] * 32
    assert tiles["corrected"] == [128] * 32
    panel = units(tiles["raw"], tiles["corrected"], 2, 4, 4, "panel", "array")
    row = units(tiles["raw"], tiles["corrected"], 2, 4, 4, "row", "array")
    assert [entry[1] for entry in panel] == [3] * 16 + [2] * 16
    assert [entry[1] for entry in row] == [6] * 8 + [4] * 8
    assert sum(entry[2] for entry in panel) == sum(entry[2] for entry in row)
    with pytest.raises(ValueError):
        squared_tiles({"bad": np.zeros((2, 8, 129))})
