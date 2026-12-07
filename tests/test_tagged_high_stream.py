from dataclasses import replace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tagged_high_stream import Contract, NO_REFERENCE, audit, schedule


def reference_sequences(rows, prefix=(), previous=None):
    if not rows:
        yield prefix
        return
    for ref in (NO_REFERENCE, len(prefix)) + (() if previous is None else (previous,)):
        yield from reference_sequences(
            rows - 1,
            (*prefix, ref),
            len(prefix) if ref == len(prefix) else previous,
        )


@pytest.mark.parametrize("port", ("1rw", "1r1w"))
@pytest.mark.parametrize("previous", (False, True))
@pytest.mark.parametrize("delay", (1, 2, 3, 4))
def test_exhaustive_small_tag_graphs_have_no_port_or_lifetime_conflict(
    port, previous, delay
):
    for refs in reference_sequences(4):
        for reuse in (False, True):
            for period, interval in ((1, 1), (2, 1), (3, 2)):
                contract = Contract(period, 5, interval, delay, port, previous)
                stream = schedule(refs, contract, reuse=reuse)
                assert audit(stream)["calendar_and_tag_replay_exact"]
                assert stream.summary["pending_numeric_fifo_bytes"] == 0


def test_zero_bypass_keeps_old_high_and_tag_replay_detects_wrong_seed():
    refs = (0, 0, NO_REFERENCE, 0, 4, 4)
    stream = schedule(refs, Contract(source_period=1, result_port="1r1w"))
    assert audit(stream)["high_seeds"] == 2
    # A duplicate late HIGH changes which seed the next LOW would sample.
    packets = list(stream.packets)
    index = next(
        i for i, packet in enumerate(packets) if packet.row == 4 and packet.high
    )
    packets[index] = replace(packets[index], row=1)
    with pytest.raises(ValueError, match="wrong HIGH"):
        audit(replace(stream, packets=tuple(packets)))


def test_even_latency_needs_counted_phase_padding_with_shared_port():
    stream = schedule((0, 0, 0, 0), Contract(source_period=1, retirement_delay=2))
    assert stream.summary["phase_padding_slots"] == 1
    assert stream.summary["postprocessor_vector_bytes_envelope"] == 3072
    assert not set(dict(stream.reads)) & set(dict(stream.writes))
    bad = replace(stream, writes=tuple((time - 1, row) for time, row in stream.writes))
    with pytest.raises(ValueError, match="retirement"):
        audit(bad)


def test_shared_port_and_raw_source_can_hide_exact_reuse_packet_savings():
    refs = (0,) * 128
    for contract in (
        Contract(source_period=2, result_port="1r1w"),
        Contract(source_period=1, result_port="1rw"),
    ):
        direct = schedule(refs, contract, reuse=False)
        reused = schedule(refs, contract)
        assert direct.summary["total_array_packets"] == 256
        assert reused.summary["total_array_packets"] == 129
        assert (
            direct.summary["isolated_context_finish_slots"]
            - reused.summary["isolated_context_finish_slots"]
            <= 1
        )
    cached = Contract(source_period=1, result_port="1r1w")
    assert schedule(refs, cached).summary["issue_span_slots"] == 129
    assert schedule(refs, cached, reuse=False).summary["issue_span_slots"] == 256


def test_single_port_conflict_is_found_even_with_correct_write_delay():
    stream = schedule((0, 0, 0, 0), Contract(source_period=1, result_port="1r1w"))
    unsafe = replace(stream, contract=replace(stream.contract, result_port="1rw"))
    with pytest.raises(ValueError, match="shared RESULT"):
        audit(unsafe)


def test_source_backlog_is_reserved_and_context_state_is_reset():
    stream = schedule(tuple(range(128)), Contract(source_period=1, join_interval=4))
    assert stream.summary["peak_ready_source_rows"] > 90
    assert stream.summary["raw_ready_source_reservation_bytes"] > 45000
    with pytest.raises(ValueError, match="last nonzero seed"):
        schedule((0, 1, 0))
    with pytest.raises(ValueError, match="integer references"):
        schedule((True,))
    with pytest.raises(ValueError, match="positive slot"):
        Contract(source_period=0)


def test_delay_changes_only_tag_and_pipeline_lifetimes():
    refs = (0, 0, 2, NO_REFERENCE, 2)
    a = schedule(refs, Contract(array_latency=2, result_port="1r1w"))
    b = schedule(refs, Contract(array_latency=257, result_port="1r1w"))
    assert a.packets == b.packets
    assert b.summary["delayed_valid_mode_tag_bits"] == 514
    assert (
        b.summary["isolated_context_finish_slots"]
        - a.summary["isolated_context_finish_slots"]
        == 255
    )
