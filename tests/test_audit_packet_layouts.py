from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_packet_layouts import audit_record, audit_demand


def record():
    # One 294-byte packed9 row and one8-byte context. Literal expected beats.
    return dict(
        compact_row_bytes=[294],
        encoded_bytes=302,
        statistics=dict(
            context_bytes=8, row_header_bytes=6, code_bytes=288, padding_bytes=0
        ),
        row_aligned_beats={"64": 6, "128": 4, "256": 3},
        row_aligned_bytes={"64": 384, "128": 512, "256": 768},
        stream_beats={"64": 5, "128": 3, "256": 2},
    )


def test_packet_accounting_matches_literal_two_transaction_stream():
    audit_record(record(), 1)


@pytest.mark.parametrize(
    "field", ("encoded_bytes", "row_header_bytes", "stream", "aligned", "length")
)
def test_corrupt_packet_statistics_are_rejected(field):
    item = deepcopy(record())
    if field == "encoded_bytes":
        item[field] += 1
    elif field == "row_header_bytes":
        item["statistics"][field] += 1
    elif field == "length":
        item["compact_row_bytes"][0] += 1
    else:
        item["stream_beats" if field == "stream" else "row_aligned_beats"]["256"] += 1
    with pytest.raises(AssertionError):
        audit_record(item, 1)


@pytest.mark.parametrize("field", ("floor", "argument", "result", "vector", "capacity"))
def test_corrupt_service_or_capacity_is_rejected(field):
    config = dict(
        argument_port="1rw",
        result_port="1r1w",
        vector_units=2,
        argument_bytes=100,
        result_bytes=100,
    )
    result = dict(
        feasible=True,
        service_floor=5,
        bottlenecks=["argument"],
        resources=dict(argument=5, result=3, vector=2),
        argument_read_beats=2,
        argument_write_beats=3,
        result_read_beats=3,
        result_write_beats=1,
        vector_jobs=3,
        reserved=dict(argument_bytes=100, result_bytes=90),
    )
    audit_demand(result, config)
    if field == "floor":
        result["service_floor"] = 4
    elif field == "capacity":
        result["reserved"]["argument_bytes"] = 101
    else:
        result["resources"][field] = 1
    with pytest.raises(AssertionError):
        audit_demand(result, config)
