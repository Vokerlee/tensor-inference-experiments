"""Independent replay must reject altered guard evidence and work ledgers."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_spatial_affine_winograd import replay_group
from probe_spatial_affine_winograd import screen_group


def fixture():
    source = np.full((1, 128, 6, 6), 100, np.int8)
    weight = np.full((130, 128, 3, 3), 70, np.int8)
    rows, arrays = screen_group(source, weight)
    for row in rows:
        row.update(group=0, activation_bits=8, weight_bits=8)
    return source, weight, rows, arrays


def test_replay_checks_nonzero_two_sided_corrections_and_integer_witness():
    source, weight, rows, arrays = fixture()
    cases = replay_group(source, weight, rows, arrays, "")
    assert len(cases) == 6
    assert any(case["integer_output_witness_columns"] for case in cases)
    assert all(case["passed"] for case in cases)


def test_changed_guard_mask_is_rejected():
    source, weight, rows, arrays = fixture()
    arrays["planes-planes-selected"][0, 0] ^= True
    with pytest.raises(AssertionError):
        replay_group(source, weight, rows, arrays, "")


def test_changed_work_counter_is_rejected():
    source, weight, rows, arrays = fixture()
    rows = deepcopy(rows)
    rows[-1]["source_offset_scalar_multiplications"] += 1
    with pytest.raises(ValueError, match="source_offset_scalar_multiplications"):
        replay_group(source, weight, rows, arrays, "")
