from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from joint_raw_winograd import Policy, axis_inventory, frontier
from panel_reuse_counts import raw_point
from raw_winograd_retention import Shape


@pytest.mark.parametrize("source", ["retained", "stripe"])
@pytest.mark.parametrize("loop", ["cohort", "panel"])
@pytest.mark.parametrize("layout", ["column", "stream"])
def test_one_panel_preserves_existing_frontier_fields(source, loop, layout):
    shape = Shape(15, 17, 512, 512)
    original = frontier(shape, Policy(source, layout, loop, "padded", "mru"))
    for expected in original["frontier"]:
        ty, tx = expected["tile_windows"]
        actual = raw_point(
            shape,
            source,
            loop,
            layout,
            1,
            axis_inventory(shape.height)[ty - 1],
            axis_inventory(shape.width)[tx - 1],
        )
        assert all(actual[name] == value for name, value in expected.items())


def test_coordinate_cache_pays_for_all_rows_and_shares_only_preparation():
    shape = Shape(32, 32, 512, 512)
    axis = axis_inventory(32)[3]
    single = raw_point(shape, "stripe", "panel", "coordinate", 1, axis, axis)
    shared = raw_point(shape, "stripe", "panel", "coordinate", 2, axis, axis)
    assert shared["arguments"]["operand_codes"]["bytes"] == 16 * 256
    assert shared["arguments"]["operand_steps_or_fifo"]["bytes"] == 16 * 4
    assert (
        shared["actions"]["fp32_transform_additions"] * 2
        == single["actions"]["fp32_transform_additions"]
    )
    assert (
        shared["actions"]["array_lhs_payload_bytes"]
        == single["actions"]["array_lhs_payload_bytes"]
    )
    assert shared["extra_actions"] == single["extra_actions"]
    assert shared["result_reserved_bytes"] > single["result_reserved_bytes"]
    with pytest.raises(ValueError):
        raw_point(shape, "stripe", "panel", "stream", 2, axis, axis)


@pytest.mark.parametrize(
    "shape, block",
    [
        (Shape(8, 8, 384, 256), 1),
        (Shape(8, 8, 256, 256), 3),
        (Shape(8, 8, 256, 130), 1),
    ],
)
def test_unsupported_tail_and_panel_contracts_reject(shape, block):
    with pytest.raises(ValueError):
        raw_point(
            shape,
            "retained",
            "cohort",
            "column",
            block,
            axis_inventory(8)[0],
            axis_inventory(8)[0],
        )
