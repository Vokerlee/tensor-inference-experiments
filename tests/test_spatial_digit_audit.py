"""Independent digit replay rejects changed masks and uncharged product pairs."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_spatial_winograd_digits import screen_group
from spatial_digit_audit import replay_digits


def fixture():
    source = np.full((1, 128, 6, 6), 100, np.int8)
    weights = np.full((130, 128, 3, 3), 70, np.int8)
    rows, saved = screen_group(source, weights)
    for row in rows:
        row["group"] = 0
    return source, weights, rows, saved


def test_independent_replay_restores_actual_integer_outputs():
    source, weights, rows, saved = fixture()
    cases = replay_digits(source, weights, rows, saved, "")
    assert len(cases) == 12
    assert all(c["passed"] and c["integer_output_witness_columns"] == 2 for c in cases)


def test_missing_high_product_is_rejected():
    source, weights, rows, saved = fixture()
    rows = deepcopy(rows)
    rows[0]["low_low_low_high_high_low_high_high_selected_vectors"][-1] -= 1
    with pytest.raises(ValueError, match="low_low"):
        replay_digits(source, weights, rows, saved, "")


def test_changed_digit_presence_is_rejected():
    source, weights, rows, saved = fixture()
    saved["0-none-none-source_digit_presence"][0, 0, 1] ^= True
    with pytest.raises(AssertionError):
        replay_digits(source, weights, rows, saved, "")
