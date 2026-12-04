"""Independent byte reference and rehashed feasible-but-delayed trace rejection."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_partial_bank_layout import audit_service, reference_words
from partial_bank_stream import pack_segments
from partial_bank_traffic import serve


def test_byte_reference_agrees_across_segment_tails():
    q = np.tile(np.array([1, 32768, -1, -32769, 0], dtype=np.int32)[:, None], (1, 128))
    classes = np.array([16, 24, 16, 24, 0], dtype=np.uint8)
    expected, offsets = reference_words(q, classes, [3, 2])
    actual = pack_segments(q, np.zeros(5, dtype=np.int16), [3, 2])
    np.testing.assert_array_equal(expected, actual.words)
    np.testing.assert_array_equal(offsets, actual.offsets)


def test_all_declared_service_policies_and_timeline_mutation():
    rng = np.random.default_rng(20261204)
    for period in (1, 2, 4):
        for capacity in (2, 4):
            events = rng.integers(0, 4, 60, dtype=np.uint8)
            result = serve(
                events,
                service_period=period,
                queue_capacity=capacity,
                observer_latency=2,
            )
            admissions = result.pop("admission_ticks")
            record = dict(
                service_period=period,
                ingress_period=1,
                queue_capacity=capacity,
                observer_latency=2,
                **result
            )
            audit_service(
                events, np.diff(admissions, prepend=0).astype(np.uint16), record
            )
    events = np.ones(2, dtype=np.uint8)
    valid_but_delayed = dict(
        service_period=1,
        ingress_period=1,
        queue_capacity=2,
        observer_latency=0,
        finish_tick=3,
        backpressure_ticks=1,
        peak_waiting_transactions=0,
        writer_transaction_count=2,
    )
    with pytest.raises(ValueError, match="nonminimal"):
        audit_service(events, np.array([0, 2], dtype=np.uint16), valid_but_delayed)
