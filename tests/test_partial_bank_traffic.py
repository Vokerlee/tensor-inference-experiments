"""Closed-form transaction cases and an independent tick-by-tick writer."""

from collections import deque
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from partial_bank_traffic import serve, transactions


def test_stream_boundaries_and_metadata_erase_some_savings():
    widths = np.full(8, 16, dtype=np.uint8)
    continuous = transactions(widths, [8])
    reset = transactions(widths, [1] * 8)
    fixed = transactions(widths, [8], mode="fixed24")
    raw = transactions(widths, [8], mode="fp32")
    assert continuous["data_transactions"] == 4
    assert fixed["data_transactions"] == 6
    assert raw["write_transactions"] == 8
    assert reset["data_transactions"] == 8
    assert reset["offset_directory_bytes"] == 36
    assert reset["write_transactions"] == 9
    assert continuous["metadata_transactions"] == fixed["metadata_transactions"] == 1


def test_all_zero_data_still_requires_metadata_and_index():
    result = transactions(np.zeros(4, dtype=np.uint8), [2, 2])
    assert result["data_transactions"] == 0
    assert result["metadata_bytes"] == 10 + 3 * 4 + 4 * 3
    assert result["write_transactions"] == 1


def explicit_tick_service(events, ingress, period, capacity, latency):
    queue = deque()
    active_end = None
    vector = writes = peak = 0
    last = -ingress + latency
    admissions = []
    tick = 0
    while vector < len(events) or queue or active_end is not None:
        if active_end is not None and tick == active_end:
            active_end = None
        if active_end is None and queue:
            queue.popleft()
            active_end = tick + period
        if vector < len(events) and tick >= max(
            latency + vector * ingress, last + ingress
        ):
            count = int(events[vector])
            available = capacity - len(queue) + int(active_end is None)
            if count <= available:
                queue.extend([1] * count)
                writes += count
                if active_end is None and queue:
                    queue.popleft()
                    active_end = tick + period
                admissions.append(tick)
                peak = max(peak, len(queue))
                last = tick
                vector += 1
        tick += 1
    return admissions, max(last + 1, tick - 1), writes, peak


def test_jump_scheduler_matches_independent_tick_simulation():
    random = np.random.default_rng(20261204)
    for _ in range(40):
        events = random.integers(0, 4, 25, dtype=np.uint8)
        for ingress in (1, 2):
            for period in (1, 3):
                for capacity in (2, 4):
                    expected, finish, writes, peak = explicit_tick_service(
                        events, ingress, period, capacity, 2
                    )
                    actual = serve(
                        events,
                        ingress_period=ingress,
                        service_period=period,
                        queue_capacity=capacity,
                        observer_latency=2,
                    )
                    np.testing.assert_array_equal(actual["admission_ticks"], expected)
                    assert actual["finish_tick"] == finish
                    assert actual["writer_transaction_count"] == writes
                    assert actual["peak_waiting_transactions"] == peak <= capacity


def test_impossible_batch_is_rejected_without_a_wait_loop():
    with pytest.raises(ValueError, match="atomic"):
        serve(np.array([3], dtype=np.uint8), queue_capacity=1)
