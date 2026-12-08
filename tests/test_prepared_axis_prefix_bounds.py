from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepared_axis_prefix_bounds import prepared_table, byte_width


def test_source_patterns_and_dead_last_coordinate():
    weights = np.full((4, 3, 256), 127, np.int32)
    table = prepared_table(weights)
    assert table[15].tolist() == [3 * 127**2 * 256, 2 * 127**2 * 256]
    assert table[8].tolist() == [0, 0]
    assert [byte_width(int(b)) for b in table[15]] == [4, 3]


def test_all_pattern_bounds_cover_actual_independent_prefixes():
    rng = np.random.default_rng(42)
    weights = rng.integers(-127, 128, (4, 7, 13), dtype=np.int32)
    table = prepared_table(weights)
    source = rng.integers(-127, 128, (4, 5, 13), dtype=np.int32)
    for pattern in range(16):
        current = source.copy()
        current[[i for i in range(4) if not pattern & (1 << i)]] = 0
        dots = np.einsum("imk,ink->imn", current, weights)
        assert np.abs(dots[0] + dots[1] + dots[2]).max() <= table[pattern, 0]
        assert np.abs(dots[1] - dots[2]).max() <= table[pattern, 1]


def test_actual_output_lane_max_is_after_combining_norms():
    weights = np.zeros((4, 2, 1), np.int32)
    weights[0, 0] = 127
    weights[1, 1] = 127
    assert prepared_table(weights)[3, 0] == 127**2


def test_no_int8_negative_extreme_in_symmetric_contract():
    with pytest.raises(ValueError):
        prepared_table(np.full((4, 2, 3), -128, np.int32))
