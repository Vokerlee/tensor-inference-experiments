"""Lossless sequential layouts charge cell tags and common scale fields."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from source_storage_counts import fine8_counts


def test_zero_constant_and_wide_cells_have_distinct_lossless_costs():
    fine = np.zeros((1, 1, 128), dtype=np.int8)
    fine[0, 0, 32:64] = 100
    fine[0, 0, 64:96] = np.arange(32)
    fine[0, 0, 96:] = np.arange(-16, 16)
    record = fine8_counts(fine, 128)
    assert record["fine8_code_and_scale_bytes"] == 132
    assert record["signed_width32_bytes"] == 4 * (0 + 8 + 6 + 5) + 4 + 4
    assert record["base_delta32_bytes"] == 4 * (0 + 0 + 5 + 5) + 8 + 4
