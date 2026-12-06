from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_winograd_representation_costs import audit_profile_row
from joint_raw_winograd import audit_weight_trace
from producer_stream_retention import ProducerPolicy, frontier as producer_frontier
from materialized_winograd_retention import (
    MaterializedPolicy,
    frontier as materialized_frontier,
)
from raw_winograd_retention import Shape
from winograd_representation_actions import ACTION_NAMES


def test_independent_source_and_phase_audits_reject_omitted_work_or_moved_weights():
    shape = Shape(31, 33, 512, 256)
    producer = ProducerPolicy(headers="current", source_layout="padded128")
    staged = MaterializedPolicy("cap8", "argument")
    for policy, profile in (
        (producer, producer_frontier(shape, producer, argument_budget=100000)),
        (staged, materialized_frontier(shape, staged, argument_budget=100000)),
    ):
        row = profile["frontier"][0]
        row["weight_replay"] = audit_weight_trace(
            row, policy.base(), profile["weight_contract"]
        )
        audit_profile_row(profile, row, ACTION_NAMES)
        for name in ("gm_raw_read_bytes", "operand_step_buffer_read_bytes"):
            bad = deepcopy(row)
            bad["actions"][name] = 0
            with pytest.raises(AssertionError):
                audit_profile_row(profile, bad, ACTION_NAMES)
        if "phases" in row:
            bad = deepcopy(row)
            bad["phases"]["prepare"]["arguments"]["cached_weight_codes"]["offset"] += 64
            with pytest.raises(AssertionError):
                audit_profile_row(profile, bad, ACTION_NAMES)
