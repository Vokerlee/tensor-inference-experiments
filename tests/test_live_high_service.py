from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from binary_high_state import DELTA, SPARSE, ZERO, prepare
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


def test_snapshot_state_updates_before_previous_join_with_paid_immutable_copies():
    high = np.zeros((8, 256), np.uint8)
    high[:, :30] = 1
    high[1:, 100] = 1
    schedule = prepare(high)
    stats, jobs, timing = simulate(
        schedule,
        Configuration(snapshot_state=True, join_period=4, shared_join_unit=False),
        live=True,
    )
    assert timing["term:1:0"][0] < timing["join:0"][1]
    assert stats["live_snapshot_copies"] == 1
    assert stats["snapshot_reference_reservation_bytes"] == 16
    # One retained dense seed and one changed snapshot serve all eight rows.
    assert stats["unelided_fifo_write_vectors"] == 8 + 2
    check_calendar(jobs, timing)


def test_timed_register_and_snapshot_replay_preserves_every_high_product():
    from live_high_service import build

    rng = np.random.default_rng(128)
    high = rng.integers(0, 2, (32, 256), dtype=np.uint8)
    high[1::4] = high[::4]
    high[2::4] = high[::4]
    high[2::4, 100] ^= 1
    high[3::4] = 0
    high[7::8, :3] = 1
    weights = rng.integers(-128, 128, (256, 8), dtype=np.int16).astype(np.int32)
    for snapshot, reference_mode in ((False, False), (True, False), (False, True)):
        schedule = prepare(high, tail_complement=True, delta_limit=0 if reference_mode else None)
        config = Configuration(snapshot_state=snapshot, reference_only=reference_mode)
        stats, jobs, timing = simulate(schedule, config, live=True)
        _, buffers = build(schedule, config, live=True)
        reference = {}
        for kind in ("dense_high", "sparse_high", "snapshots"):
            for producer, consumers in buffers[kind]:
                for consumer in (consumers if isinstance(consumers, tuple) else (consumers,)):
                    if isinstance(consumer, str) and consumer.startswith("join:"):
                        reference[consumer] = producer
        events = []
        for job in jobs:
            start, finish = timing[job.name]
            events.extend(((start, 1, job.name), (finish, 0, job.name)))
        retained = np.zeros(8, np.int32)
        values = {}
        inflight = {}
        for _, phase, name in sorted(events):
            row = int(name.split(":")[1])
            if phase == 0:
                if name in inflight:
                    values[name] = inflight.pop(name)
                    if name.startswith(("commit:", "term:")):
                        retained = values[name].copy()
                continue
            if name.startswith("high:"):
                inflight[name] = schedule.high[row].astype(np.int32) @ weights
            elif name.startswith("commit:"):
                inflight[name] = values[f"high:{row}"].copy()
            elif name.startswith("term:"):
                term = int(name.split(":")[2])
                k, sign = schedule.updates[row][term]
                old = np.zeros_like(retained) if schedule.routes[row] == SPARSE and term == 0 else retained
                inflight[name] = old + sign * weights[k]
            elif name.startswith("snapshot:"):
                inflight[name] = retained.copy()
            elif name.startswith("join:"):
                actual = np.zeros_like(retained) if schedule.routes[row] == ZERO else values[reference[name]] if snapshot or reference_mode else retained
                np.testing.assert_array_equal(actual, schedule.high[row].astype(np.int32) @ weights)
        check_calendar(jobs, timing)


def test_exact_reference_reuse_needs_neither_state_copies_nor_commits():
    high = np.zeros((8, 256), np.uint8)
    high[:, :30] = 1
    high[4:] = 0
    high[4:, :2] = 1
    schedule = prepare(high, delta_limit=0)
    stats, jobs, timing = simulate(schedule, Configuration(reference_only=True), live=True)
    assert stats["array_jobs"] == 9
    assert stats["sparse_update_jobs"] == 2
    assert stats["live_snapshot_copies"] == stats["live_dense_state_commits"] == 0
    assert stats["receiver_state_reservation_bytes"] == 0
    assert stats["snapshot_reference_reservation_bytes"] == 16
    check_calendar(jobs, timing)
