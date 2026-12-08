import copy
from dataclasses import asdict
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_panel_representations import audit_point
from joint_raw_winograd import axis_inventory
from panel_reuse_counts import raw_point
from panel_reuse_producer import producer_point
from producer_stream_retention import ProducerPolicy
from raw_winograd_retention import Shape


def examples():
    shape = Shape(31, 33, 512, 512)
    y, x = axis_inventory(31)[3], axis_inventory(33)[4]
    for source in ("retained", "stripe"):
        for loop in ("cohort", "panel"):
            for block in (1, 2, 4):
                for layout in ("coordinate", "column"):
                    profile = dict(
                        shape=asdict(shape),
                        representation="raw",
                        panel_block=block,
                        layout=layout,
                        policy=dict(source=source, loop=loop),
                    )
                    yield profile, raw_point(shape, source, loop, layout, block, y, x)
                for header in ("source", "current"):
                    policy = ProducerPolicy(source, loop, headers=header)
                    for parts in (1, 2):
                        profile = dict(
                            shape=asdict(shape),
                            representation="producer",
                            panel_block=block,
                            layout="coordinate",
                            policy=asdict(policy),
                            parts=parts,
                        )
                        yield (
                            profile,
                            producer_point(
                                shape, policy, "coordinate", block, y, x, parts=parts
                            ),
                        )


def test_independent_actions_cover_tails_headers_caches_and_digit_envelopes():
    for profile, row in examples():
        audit_point(profile, row)


def test_direct_fill_is_checked_as_a_distinct_action_graph():
    shape = Shape(31, 33, 512, 512)
    y, x = axis_inventory(31)[3], axis_inventory(33)[4]
    policy = ProducerPolicy("stripe", "panel")
    profile = dict(
        shape=asdict(shape),
        representation="producer",
        panel_block=2,
        layout="coordinate",
        fill="direct",
        policy=asdict(policy),
        parts=1,
    )
    row = producer_point(shape, policy, "coordinate", 2, y, x, fill="direct")
    audit_point(profile, row)
    row["actions"]["operand_code_buffer_write_bytes"] -= 1
    with pytest.raises(AssertionError):
        audit_point(profile, row)


@pytest.mark.parametrize(
    "field",
    [
        "result_reserved_bytes",
        "argument_reserved_bytes",
        "weight_fetches",
        "array_result_payload_bytes",
        "operand_code_buffer_write_bytes",
        "prepared_exponent_read_bytes",
        "prepared_mask_write_bits",
    ],
)
def test_missing_residency_transfers_or_repeated_metadata_reject(field):
    profile, row = next(
        (p, r)
        for p, r in examples()
        if p["representation"] == "producer" and p["panel_block"] == 2
    )
    bad = copy.deepcopy(row)
    target = (
        bad["actions"]
        if field in bad["actions"]
        else bad["extra_actions"]
        if field in bad["extra_actions"]
        else bad
    )
    target[field] -= 1
    with pytest.raises(AssertionError):
        audit_point(profile, bad)
