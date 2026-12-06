from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from joint_raw_winograd import Policy, frontier as raw_frontier
from raw_winograd_retention import Shape
from winograd_representation_actions import ACTION_NAMES, actions, raw_actions


def test_raw_adapter_preserves_old_counts_and_declared_units():
    shape = Shape(7, 9, 512, 256)
    profile = raw_frontier(shape, Policy(cache="mru"))
    for row in profile["frontier"]:
        vector = raw_actions(shape, row)
        assert set(vector) == set(ACTION_NAMES)
        assert vector["gm_raw_read_bytes"] == row["general_source_bytes"]
        assert vector["dense_i8_macs"] == row["padded_integer_macs"]
        assert vector["post_fp32_division_values"] == row["frontend_division_values"]
    with pytest.raises(ValueError):
        actions(unknown=1)
    with pytest.raises(ValueError):
        actions(gm_raw_read_bytes=-1)
