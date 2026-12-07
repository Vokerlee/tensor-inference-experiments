from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from binary_high_state import prepare
from live_high_service import Configuration, Job, dispatch, simulate


def check_calendar(jobs, timing):
    reservations = defaultdict(list)
    for job in jobs:
        start, finish = timing[job.name]
        assert start >= job.release and finish == start + job.latency
        assert all(start >= timing[parent][1] for parent in job.dependencies)
        reservations[job.primary].append((start, start + job.occupancy))
        if job.argument_read:
            reservations["arg"].append((start, start + 1))
    for intervals in reservations.values():
        ordered = sorted(intervals)
        assert all(left[1] <= right[0] for left, right in zip(ordered, ordered[1:]))


def test_array_issue_overlaps_latency_without_serializing_independent_jobs():
    jobs = [Job(str(i), "array", 1, 128, 0, (), (0, i)) for i in range(4)]
    timing = dispatch(jobs)
    assert timing == {str(i): (i, i + 128) for i in range(4)}
    check_calendar(jobs, timing)


def test_live_register_waits_for_previous_join_before_it_is_overwritten():
    high = np.zeros((8, 256), np.uint8)
    high[:, :30] = 1
    high[1:, 100] = 1
    schedule = prepare(high)
    stats, jobs, timing = simulate(schedule, Configuration(), live=True)
    assert timing["term:1:0"][0] >= timing["join:0"][1]
    assert stats["array_jobs"] == 9
    assert stats["live_dense_state_commits"] == 1
    check_calendar(jobs, timing)


def test_baseline_can_prepare_future_sparse_results_before_first_low_arrives():
    high = np.zeros((8, 256), np.uint8)
    high[:, 0] = 1
    stats, jobs, timing = simulate(prepare(high, live=False), Configuration(), live=False)
    assert timing["term:7:0"][1] < timing["low:0"][1]
    assert stats["unconsumed"]["sparse_high"]["peak_vectors"] == 8
    check_calendar(jobs, timing)


def test_shared_argument_reads_and_sparse_vector_occupancy_are_paid():
    rng = np.random.default_rng(411)
    for shared_join in (False, True):
        high = rng.integers(0, 2, (32, 256), dtype=np.uint8)
        high[1::2] = high[::2]
        for live in (False, True):
            stats, jobs, timing = simulate(
                prepare(high, live=live),
                Configuration(vector_period=4, shared_argument_port=True, shared_join_unit=shared_join),
                live=live,
            )
            assert stats["join_jobs"] == 32
            check_calendar(jobs, timing)


def test_cycles_and_invalid_configurations_are_rejected():
    with pytest.raises(ValueError, match="positive"):
        Configuration(source_period=0)
    with pytest.raises(ValueError, match="cyclic"):
        dispatch([Job("a", "array", 1, 1, 0, ("b",), (0,)), Job("b", "array", 1, 1, 0, ("a",), (0,))])
