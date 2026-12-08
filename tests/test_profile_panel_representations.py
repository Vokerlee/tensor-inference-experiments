from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from materialized_winograd_retention import MaterializedPolicy, frontier
from profile_panel_representations import inherited_materialized
from raw_winograd_retention import Shape


def test_inherited_materialized_uses_recorded_allowance_and_keeps_old_actions():
    shape = Shape(8, 8, 256, 256)
    original = frontier(shape, MaterializedPolicy(), stage_budget=4 * 1024**2)
    (profile,) = inherited_materialized({"profiles": [original]}, shape)
    assert profile["stage_budget"] == 4 * 1024**2
    assert profile["panel_block"] == 1
    for row, parent in zip(profile["frontier"], original["frontier"], strict=True):
        assert row["actions"] == parent["actions"]
        assert row["result_reserved_bytes"] == parent["result_reserved_bytes"]
        assert row["extra_actions"]["operand_code_buffer_read_bytes"] == (
            16 * 4 * 4 * 256 * 3
        )
