from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_contiguous_high import reference_work
from binary_high_state import prepare


def test_independent_counts_cover_dense_zero_hold_and_complement_transitions():
    high = np.zeros((8, 256), np.uint8)
    high[0, :30] = 1
    high[2:4] = high[0]
    high[3, 100] = 1
    high[4:] = 1
    high[4, :2] = 0
    high[5, :3] = 0
    high[6, :5] = 0
    for complement in (False, True):
        for live in (False, True):
            expected = reference_work(high, np.ones(8, bool), np.zeros(8, np.int16), complement=complement, live=live)
            subject = prepare(high, tail_complement=complement, live=live)
            for key, value in subject.statistics.items():
                if key in expected:
                    assert value == expected[key], key
