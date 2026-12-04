"""Exact enumeration certifies packet optimality and deterministic tie handling."""

from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from integer_packet_budget import observe, select


def test_packet_selector_matches_all81_allocations_for_every_tolerance():
    rng = np.random.default_rng(20261204)
    fine = rng.integers(-127, 128, (35, 1, 128), dtype=np.int16).astype(np.int8)
    fine[0] = 0
    fine[1] = 1
    fine[2] = 127
    stats = observe(fine)
    cells = fine.reshape(-1, 4, 32).astype(np.int32)
    for j in range(2, 9):
        actual = select(stats, tolerance_bits=j)
        for i in range(len(fine)):
            norm = int(np.square(cells[i]).sum())
            budget = (norm - (norm + 8191) // 8192) >> (2 * j)
            candidates = []
            for modes in product(range(3), repeat=4):
                error = 0
                for cell, mode in enumerate(modes):
                    bits = (4, 6, 8)[mode]
                    step = 1 << (8 - bits)
                    codes = np.clip(
                        np.rint(cells[i, cell].astype(np.float64) / step),
                        -(1 << (bits - 1)),
                        (1 << (bits - 1)) - 1,
                    )
                    error += int(np.square(step * codes - cells[i, cell]).sum())
                tag = sum(mode << (2 * cell) for cell, mode in enumerate(modes))
                if error <= budget:
                    candidates.append((64 + 8 * sum(modes), error, tag))
            expected = min(candidates)
            assert (
                tuple(
                    int(actual[key][i])
                    for key in (
                        "source_code_bytes",
                        "increment_squared_codes",
                        "mode_byte",
                    )
                )
                == expected
            )


def test_invalid_packet_statistics_are_rejected():
    good = observe(np.zeros((1, 1, 128), dtype=np.int8))
    bad = good.copy()
    bad[0, 0, 1] = 1
    for invalid in (bad, good.astype(np.int64), good[:, :3]):
        with pytest.raises(ValueError):
            select(invalid)


def test_pooled_budget_never_costs_more_than_feasible_independent_cells():
    rng = np.random.default_rng(311)
    stats = observe(
        rng.integers(-127, 128, (100, 1, 128), dtype=np.int16).astype(np.int8)
    )
    for j in range(2, 9):
        pooled = select(stats, tolerance_bits=j)
        cells = select(stats, tolerance_bits=j, allocation="cells")
        assert (pooled["source_code_bytes"] <= cells["source_code_bytes"]).all()
        assert (cells["increment_squared_codes"] <= cells["budget_squared_codes"]).all()
