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


def test_group_probe_prices_new_compensation_without_uint8_overflow():
    from array_evidence_audit import array_identity
    from probe_binary_high_state import observe

    values = np.full((1, 2, 8), 510, np.float32)
    values[..., :3] = 201
    group = observe(
        {"family": "sana-dc-ae-post-f2"},
        values,
        {"source_identity": array_identity(values)},
    )
    assert len(group["cases"]) == 4
    for case in group["cases"]:
        if case["tail_complement"]:
            assert case["statistics"]["added_offset_rows"] == 2
