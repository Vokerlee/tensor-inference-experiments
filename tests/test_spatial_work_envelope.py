from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from spatial_work_envelope import Contract, envelope


def sample():
    return dict(
        source_values=1280,
        dense_matrix_vector_issues=20,
        retained_matrix_vector_issues=10,
        dense_fused_partial_bias_uops=30,
        retained_fused_partial_bias_uops=20,
        final_vectors=10,
        inverse_add_uops=24,
        queries=dict(cold=40, last=24),
        fixed_packed_bytes={str(bits): 160 * bits for bits in (5, 6, 7, 8)},
        packed_source_bytes=512,
    )


def test_source_format_and_reuse_can_hide_matrix_work_reduction():
    record = sample()
    slow = envelope(record, Contract(source_bytes=64))
    assert slow["dense"] == slow["candidate"] == 80
    packed = envelope(record, Contract(source="packed", source_bytes=64))
    assert packed["dense"] == 30 and packed["candidate"] == 20
    assert packed["candidate_demands"]["final_write"] == 10


def test_shared_arithmetic_and_query_work_remain_paid():
    record = sample()
    separate = envelope(record, Contract(source="packed", inverse_lanes=4))
    shared = envelope(record, Contract(source="packed", inverse_lanes=0))
    assert separate["candidate"] == 20 and shared["candidate"] == 44
    queried = envelope(record, Contract(source="packed", query_units=1))
    hinted = envelope(
        record, Contract(source="packed", query_units=1, predictor="last")
    )
    assert queried["candidate"] == 40 and hinted["candidate"] == 24


@pytest.mark.parametrize(
    "arguments",
    [
        dict(source_bytes=0),
        dict(query_units=-1),
        dict(inverse_lanes=-1),
        dict(source="native"),
        dict(fixed_bits=3),
    ],
)
def test_unsupported_resource_contracts_reject(arguments):
    with pytest.raises(ValueError):
        Contract(**arguments)
