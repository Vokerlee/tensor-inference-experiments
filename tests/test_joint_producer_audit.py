from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_joint_producer_winograd import audit_row
from joint_producer_winograd import Policy, Shape, frontier
from joint_raw_winograd import audit_weight_trace, weight_contract


@pytest.mark.parametrize(
    "field",
    [
        "prepass_general_source_io_bytes",
        "maximum_digit_vectors",
        "matrix_output_payload_bytes_maximum",
    ],
)
def test_independent_audit_rejects_underpriced_source_or_digit_work(field):
    shape = Shape(7, 9, 512, 256)
    policy = Policy(source="stripe", frontend="stream", loop="panel", cache="mru")
    profile = frontier(shape, policy, line_bytes=131072)
    row = deepcopy(profile["frontier"][0])
    row["weight_replay"] = audit_weight_trace(
        row, policy, weight_contract(shape, policy)
    )
    audit_row(profile, row)
    row[field] -= 1
    with pytest.raises(AssertionError):
        audit_row(profile, row)


def test_independent_audit_rejects_unreserved_async_metadata():
    shape = Shape(8, 8, 128, 128)
    policy = Policy(frontend="stream", cache="mru")
    profile = frontier(shape, policy)
    row = deepcopy(profile["frontier"][0])
    row["weight_replay"] = audit_weight_trace(
        row, policy, weight_contract(shape, policy)
    )
    audit_row(profile, row)
    row["arguments"]["async_source_exponents"]["bytes"] = 0
    with pytest.raises(AssertionError):
        audit_row(profile, row)
