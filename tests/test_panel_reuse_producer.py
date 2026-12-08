from itertools import product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from joint_raw_winograd import axis_inventory
from panel_reuse_producer import producer_point
from producer_stream_retention import ProducerPolicy, frontier
from raw_winograd_retention import Shape


def test_original_stream_keeps_complete_actions_and_reservations():
    shape = Shape(15, 17, 512, 512)
    for source, loop, headers in product(
        ("retained", "stripe"), ("cohort", "panel"), ("source", "current")
    ):
        policy = ProducerPolicy(source, loop, headers=headers)
        profile = frontier(shape, policy)
        for expected in profile["frontier"]:
            ty, tx = expected["tile_windows"]
            y, x = (
                axis_inventory(shape.height)[ty - 1],
                axis_inventory(shape.width)[tx - 1],
            )
            for parts, field in ((1, "actions"), (2, "two_part_actions")):
                actual = producer_point(shape, policy, "stream", 1, y, x, parts=parts)
                assert actual["actions"] == expected[field]
                for name in (
                    "arguments",
                    "argument_reserved_bytes",
                    "result_reserved_bytes",
                ):
                    assert actual[name] == expected[name]


def test_retained_cache_pays_for_staging_copy_and_per_panel_results():
    shape = Shape(32, 32, 512, 512)
    axis = axis_inventory(32)[3]
    policy = ProducerPolicy("stripe", "panel", headers="current")
    single = producer_point(shape, policy, "coordinate", 1, axis, axis)
    shared = producer_point(shape, policy, "coordinate", 2, axis, axis)
    two = producer_point(shape, policy, "coordinate", 2, axis, axis, parts=2)
    assert shared["arguments"]["digit_rows"]["bytes"] == 512
    assert shared["arguments"]["prepared_digit_rows"]["bytes"] == 16 * 512
    assert (
        shared["actions"]["int16_transform_additions"] * 2
        == single["actions"]["int16_transform_additions"]
    )
    for name in (
        "array_result_payload_bytes",
        "fp32_epilogue_multiplications",
        "operand_step_buffer_write_bytes",
        "rowmask_write_bits",
    ):
        assert shared["actions"][name] == single["actions"][name]
    assert (
        two["actions"]["array_result_payload_bytes"]
        == 2 * shared["actions"]["array_result_payload_bytes"]
    )
    assert (
        two["actions"]["operand_code_buffer_write_bytes"]
        > shared["actions"]["operand_code_buffer_write_bytes"]
    )
    assert (
        shared["extra_actions"]["prepared_exponent_write_bytes"] * 2
        == single["extra_actions"]["prepared_exponent_write_bytes"]
    )
    assert (
        shared["extra_actions"]["prepared_exponent_read_bytes"]
        == single["extra_actions"]["prepared_exponent_read_bytes"]
    )
    with pytest.raises(ValueError):
        producer_point(shape, policy, "stream", 2, axis, axis)


def test_direct_fill_writes_both_slots_without_a_conditional_copy():
    shape = Shape(32, 32, 512, 512)
    axis = axis_inventory(32)[3]
    policy = ProducerPolicy()
    copied = producer_point(shape, policy, "coordinate", 2, axis, axis)
    direct = producer_point(shape, policy, "coordinate", 2, axis, axis, fill="direct")
    two = producer_point(
        shape, policy, "coordinate", 2, axis, axis, parts=2, fill="direct"
    )
    assert copied["arguments"] == direct["arguments"] == two["arguments"]
    assert (
        direct["actions"]["operand_code_buffer_write_bytes"]
        == two["actions"]["operand_code_buffer_write_bytes"]
    )
    assert (
        copied["actions"]["operand_code_buffer_write_bytes"] * 2
        == direct["actions"]["operand_code_buffer_write_bytes"] * 3
    )
    assert (
        direct["extra_actions"]["operand_code_buffer_read_bytes"] * 2
        == two["extra_actions"]["operand_code_buffer_read_bytes"]
    )
