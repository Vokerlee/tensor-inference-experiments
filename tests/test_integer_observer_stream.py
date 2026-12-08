from dataclasses import replace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from integer_observer_stream import Contract, schedule


def test_one_group_feedback_latency_is_paid():
    c = Contract(lanes=128, contexts=1, adder_latency=4)
    result = schedule([256], c)
    assert [event[2] for event in result["events"]] == [0, 4]
    assert result["totals"]["finish"] == 37
    assert result["totals"]["idle_before_last_issue"] == 3
    no_forward = schedule([256], replace(c, same_tick_forwarding=False))
    assert [event[2] for event in no_forward["events"]] == [0, 5]


def test_interleaving_and_context_reuse_wait_for_last_write():
    c = Contract(lanes=128, contexts=4, adder_latency=4)
    result = schedule([256] * 8, c)
    assert [event[2] for event in result["events"][:8]] == list(range(8))
    first_next = result["events"][8]
    assert first_next[0] == 4 and first_next[2] == result["group_ready"][0]
    assert result["reservations"]["source_read_ports"] == 1
    assert result["reservations"]["source_code_fixed_slot_bytes"] == 2048


def test_valid_tails_and_active_add_counts_remain_separate_from_ports():
    result = schedule([1, 31, 33, 255], Contract(lanes=32, contexts=2))
    totals = result["totals"]
    assert totals["issued_reads"] == 12
    assert totals["valid_codes"] == 320
    assert totals["masked_tail_lanes"] == 64
    assert totals["scalar_tree_additions"] + totals[
        "scalar_accumulator_additions"
    ] == 3 * (320 - 4)
    assert result["reservations"]["instantiated_tree_adders"] == 93


@pytest.mark.parametrize(
    "arguments",
    [
        dict(lanes=3),
        dict(contexts=0),
        dict(adder_latency=0),
        dict(lookup_latency=-1),
        dict(same_tick_forwarding=1),
    ],
)
def test_invalid_service_rejects(arguments):
    with pytest.raises(ValueError):
        Contract(**arguments)


@pytest.mark.parametrize("lengths", [[], [0], [257], [1.0]])
def test_invalid_groups_reject(lengths):
    with pytest.raises(ValueError):
        schedule(lengths, Contract())
