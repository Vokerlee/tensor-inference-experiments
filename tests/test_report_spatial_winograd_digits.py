"""Coarse empty-digit bypass must not be presented as fine-row compaction gain."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_spatial_winograd_digits import cohort_costs


def test_fine_compaction_can_beat_cohort_but_does_not_get_all_its_credit():
    lhs = np.zeros((16, 4, 2), bool)
    rhs = np.zeros((16, 1, 2), bool)
    lhs[:, :, 0] = True
    rhs[:, :, 0] = True
    lhs[0, 0, 1] = True
    direct = np.full(4, 20, np.int64)
    fine, forced_fine = cohort_costs(lhs, rhs, direct, 1)
    coarse, forced_coarse = cohort_costs(lhs, rhs, direct, 4)
    assert (fine, coarse) == (65, 68)
    assert (forced_fine, forced_coarse) == (65, 68)
    assert 80 - coarse == 12 and coarse - fine == 3


def test_short_final_cohort_and_zero_direct_rows():
    lhs = np.ones((16, 5, 2), bool)
    rhs = np.ones((16, 1, 2), bool)
    direct = np.array([0, 20, 20, 20, 20])
    selected, forced = cohort_costs(lhs, rhs, direct, 4)
    assert selected == 80 and forced == 5 * 64
