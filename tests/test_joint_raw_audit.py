from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_joint_raw_winograd import audit_row, replay
from joint_raw_winograd import (
    Policy,
    Shape,
    audit_weight_trace,
    frontier,
    weight_contract,
)
from operand_replacement import replacement_trace
from array_evidence_audit import array_identity
import numpy as np


def test_independent_replay_matches_all_policy_fingerprints():
    refs = np.tile(np.arange(7, dtype=np.int32), 5)
    for policy in ("min", "mru", "cold", "pinned"):
        protected = (0, 1) if policy == "pinned" else ()
        trace = replacement_trace(refs, 3, policy=policy, protected=protected)
        assert replay(7, 5, 3, policy)["trace"] == array_identity(trace)


def test_count_auditor_accepts_valid_rows_and_rejects_omitted_costs():
    shape = Shape(7, 9, 32, 256)
    for policy in (
        Policy(),
        Policy("stripe", "stream", "panel", "compact-expanded", "mru"),
    ):
        profile = frontier(shape, policy, line_bytes=131072)
        row = profile["frontier"][0]
        row["weight_replay"] = audit_weight_trace(
            row, policy, weight_contract(shape, policy)
        )
        audit_row(profile, row)
        for key in (
            "general_source_bytes",
            "array_program_code_bytes",
            "frontend_scale_rows",
        ):
            bad = deepcopy(row)
            bad[key] = 0
            with pytest.raises(AssertionError):
                audit_row(profile, bad)
        bad = deepcopy(row)
        bad["arguments"]["operand_steps_or_fifo"]["bytes"] = 0
        with pytest.raises(AssertionError):
            audit_row(profile, bad)
