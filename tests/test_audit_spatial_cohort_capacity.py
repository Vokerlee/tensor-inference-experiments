"""Reject corrupt resource inventories without relying on equality of planners."""

import copy
from dataclasses import asdict
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_spatial_cohort_capacity import check_plan
from spatial_cohort_capacity import CapacityContract, SourceLayout, plan


def specimen():
    contract = CapacityContract(1 << 20, 1 << 18, 32768, 16384)
    observation = dict(
        crop_size=0, case="direct-pot6", scratch=dict(encoder=32768, receiver=16384)
    )
    source = SourceLayout(768, 64, direct_bits=6)
    observation["crop_size"] = 32
    return observation, dict(contract=asdict(contract), **plan(source, contract))


def test_independent_replay_and_each_memory_edge_corruption():
    observation, row = specimen()
    assert check_plan(observation, row, 768, []) == row["cohort_count"]
    for key in (
        "argument_peak_bytes",
        "result_peak_bytes",
        "dense_rows",
        "source_bytes",
        "rhs_reserved_bytes",
    ):
        altered = copy.deepcopy(row)
        altered["cohorts"][0][key] -= 1
        with pytest.raises(AssertionError):
            check_plan(observation, altered, 768, [])
    for key in (
        "rhs_array_programming_events",
        "rhs_backing_fetch_events",
        "final_fp32_output_bytes",
        "raw_feedback_bytes",
    ):
        altered = copy.deepcopy(row)
        altered[key] += 1
        with pytest.raises(AssertionError):
            check_plan(observation, altered, 768, [])
