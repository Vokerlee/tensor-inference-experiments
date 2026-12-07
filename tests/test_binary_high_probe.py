from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from binary_high_state import prepare
from probe_binary_high_state import verify


def test_independent_route_oracle_rejects_an_edited_transition():
    high = np.zeros((2, 256), np.uint8)
    high[0, :30] = 1
    high[1] = high[0]
    high[1, 200] = 1
    schedule = prepare(high)
    verify(schedule)
    with pytest.raises(AssertionError):
        verify(replace(schedule, updates=(schedule.updates[0], ((201, 1),))))
