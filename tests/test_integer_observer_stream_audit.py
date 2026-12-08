from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from integer_observer_stream import Contract, schedule
from integer_observer_stream_audit import audit, check_register_lifetimes


@pytest.mark.parametrize("lanes", [1, 16, 128, 256])
@pytest.mark.parametrize("contexts", [1, 3])
@pytest.mark.parametrize("forwarding", [True, False])
@pytest.mark.parametrize("early", [True, False])
def test_independent_replay_covers_tails_contexts_and_feedback(
    lanes, contexts, forwarding, early
):
    lengths = [1, 31, 33, 127, 128, 129, 255, 256]
    trace = schedule(
        lengths,
        Contract(
            lanes=lanes,
            contexts=contexts,
            adder_latency=3,
            same_tick_forwarding=forwarding,
            early_reuse=early,
        ),
    )
    result = audit(trace, lengths)
    assert result["groups"] == 8


def test_early_reuse_keeps_tagged_prefixes_and_charges_group_pipeline():
    lengths = [256] * 8
    strong = schedule(
        lengths, Contract(lanes=128, contexts=4, adder_latency=4, early_reuse=True)
    )
    conservative = schedule(lengths, Contract(lanes=128, contexts=4, adder_latency=4))
    assert [row[2] for row in strong["events"]] == list(range(16))
    assert strong["totals"]["finish"] == 48
    assert conservative["totals"]["finish"] > 48
    assert strong["reservations"]["early_reuse_group_tag_bits"] == 99
    audit(strong, lengths)


def test_symbolic_read_before_prefix_write_rejects():
    events = [[0, 0, 0, 0, 1, 1, 4], [0, 0, 1, 1, 1, 2, 5]]
    with pytest.raises(AssertionError):
        check_register_lifetimes(events, [2])


@pytest.mark.parametrize("damage", ["issue", "reuse", "read", "rom", "state", "finish"])
def test_damaged_service_and_resource_fields_reject(damage):
    lengths = [256, 129, 1]
    trace = deepcopy(schedule(lengths, Contract()))
    if damage == "issue":
        trace["events"][1][2] = 0
    elif damage == "reuse":
        trace["events"][1][1] = trace["events"][0][1]
    elif damage == "read":
        trace["totals"]["source_read_word_bytes"] -= 1
    elif damage == "rom":
        trace["reservations"]["logical_lookup_contents_bits"] //= 32
    elif damage == "state":
        trace["reservations"]["reduction_pipeline_field_bits"] = 0
    else:
        trace["totals"]["finish"] -= 1
    with pytest.raises(AssertionError):
        audit(trace, lengths)
