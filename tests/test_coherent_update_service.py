"""Closed-form work and an independent trace/port/recurrence checker."""

from collections import Counter
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coherent_update_service import Contract, packets, simulate


def program(rows=2, groups=2, *, active=True):
    # One real orbit and one complex pair; phase1 may independently vanish.
    return tuple(
        (
            ((active,) * rows,),
            ((active,) * rows, (False,) * rows, (active,) * rows),
        )
        for _ in range(groups)
    )


@pytest.mark.parametrize("format", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("queue", [1, 4, 16])
def test_closed_form_keeps_zero_events_conversions_and_raw_prefixes(
    format, active, queue
):
    result = simulate(program(active=active), 7, format, Contract(queue_packets=queue))
    width = 4 if format == "fp32" else 2
    assert result["logical_packet_opportunities"] == 16
    assert result["array_vectors"] == (12 if active else 0)
    assert result["fixed_fp32_return_bytes"] == (12 if active else 0) * 512
    assert result["update_arithmetic_vector_operations"] == 48
    assert result["update_conversion_vector_operations"] == (
        24 if format != "fp32" else 0
    )
    assert (
        result["state_update_read_bytes"]
        == result["state_update_write_bytes"]
        == 12 * 7 * width
    )
    assert result["state_initialization_write_bytes"] == 6 * 7 * width
    assert result["prefix_read_bytes"] == 12 * 512
    assert result["prefix_write_bytes"] == 8 * 512
    assert result["prefix_arena_bytes"] == 2 * 2 * 512
    assert result["peak_queue_packets"] <= queue
    assert "reverse-subtract-a" not in result["work"]
    assert "add-b" not in result["work"]
    if queue == 1:
        assert result["coordinate_schedule_slots"] == (117 if format != "fp32" else 93)
    assert (
        result["coordinate_schedule_slots"]
        >= result["update_arithmetic_vector_operations"]
    )


@pytest.mark.parametrize("shared", [False, True])
def test_trace_respects_capacity_dependencies_and_recurrence(shared):
    contract = Contract(
        arithmetic_vectors=2, conversion_vectors=None if shared else 1, queue_packets=8
    )
    result = simulate(program(rows=4, groups=3), 128, "fp16", contract, trace=True)
    prefix, locks, versions, last = {}, {}, Counter(), {}
    real_completed = set()
    arrived = set()
    for frame in result["trace"]:
        resources = Counter()
        assert frame["occupancy"] <= contract.queue_packets
        for g, orbit, phase, row, stage in frame["operations"]:
            key, owner = (g, orbit, phase, row), (g, orbit, row)
            assert key in arrived, (
                "a packet stage cannot execute before its descriptor arrives"
            )
            assert last.get(key, -1) < frame["slot"]
            last[key] = frame["slot"]
            if stage.startswith("save-"):
                resources["prefix-write"] += 1
                cell = (int(stage == "save-b"), row)
                assert cell not in prefix
                prefix[cell] = owner
            elif stage.startswith("read-"):
                resources["prefix-read"] += 1
                cell = (int(stage == "read-b-release"), row)
                assert prefix[cell] == owner
                if stage == "read-a-release":
                    assert owner in real_completed
                if stage.endswith("release"):
                    del prefix[cell]
            elif stage == "state-read":
                resources["state-read"] += 1
                plane = 0 if orbit == 0 else phase
                cell = plane, row
                assert cell not in locks and versions[cell] == g
                locks[cell] = owner
            elif stage == "state-write":
                resources["state-write"] += 1
                plane = 0 if orbit == 0 else phase
                cell = plane, row
                assert locks.pop(cell) == owner
                versions[cell] += 1
            else:
                resources[
                    "conversion"
                    if stage in ("widen", "narrow") and not shared
                    else "arithmetic"
                ] += 1
                if stage == "real":
                    real_completed.add(owner)
        if frame["incoming"] is not None:
            key = tuple(frame["incoming"])
            assert key not in arrived
            arrived.add(key)
        assert resources["arithmetic"] <= 2
        assert resources["conversion"] <= (0 if shared else 1)
        assert all(
            resources[k] <= 1
            for k in ("prefix-read", "prefix-write", "state-read", "state-write")
        )
    assert not prefix and not locks
    assert len(versions) == 12 and set(versions.values()) == {3}


def test_small_fifo_can_bottleneck_even_with_many_arithmetic_units():
    small = simulate(
        program(rows=16),
        128,
        "fp16",
        Contract(arithmetic_vectors=8, conversion_vectors=8, queue_packets=1),
    )
    larger = simulate(
        program(rows=16),
        128,
        "fp16",
        Contract(arithmetic_vectors=8, conversion_vectors=8, queue_packets=16),
    )
    assert small["coordinate_schedule_slots"] > larger["coordinate_schedule_slots"]
    assert small["descriptor_backpressure_slots"] > 0
    assert (
        small["update_arithmetic_vector_operations"]
        == larger["update_arithmetic_vector_operations"]
    )


@pytest.mark.parametrize(
    "kwargs",
    [dict(queue_packets=0), dict(conversion_vectors=0), dict(state_reads=True)],
)
def test_invalid_service_contracts_reject(kwargs):
    with pytest.raises(ValueError):
        Contract(**kwargs)


def test_incomplete_or_untyped_groups_cannot_drop_a_phase():
    for groups in (
        (),
        ((((True,), (True,)),),),
        ((((1,),),),),
        ((((True,),),), (((True, False),),)),
    ):
        with pytest.raises(ValueError):
            packets(groups, narrow=True)
