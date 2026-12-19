"""Find shortest issue schedules for an ordered LHS reader with finite staging."""

import argparse
from dataclasses import dataclass
from itertools import product
import json


@dataclass(frozen=True)
class Stream:
    name: str
    packets: int
    payload: int
    inline: int = 0
    side: int = 0
    packet_locked: bool = False

    @property
    def size(self):
        return self.payload + self.inline

    def payload_arrived(self, position):
        complete, partial = divmod(position, self.size)
        return complete * self.payload + max(0, partial - self.inline)


def earliest(stream, port, slots, releases, metadata_port=0, metadata_ready=0):
    """Expand all allowed read advances and issue decisions at each tick.

    Issue consumes one full payload after reads, with no transient capacity
    borrowing. Inline headers are demultiplexed into preallocated metadata
    storage. Side metadata arrives in order and occupies the same storage.
    A release tick captures an external prerequisite for the corresponding issue.
    """
    assert len(releases) == stream.packets and slots > 0 and port > 0
    assert not stream.side or metadata_port > 0
    capacity = slots * stream.payload
    end = stream.packets * stream.size
    states = {(0, 0)}
    history = []
    limit = max((*releases, metadata_ready)) + end + stream.packets
    for tick in range(1, limit + 1):
        next_states = {}
        for position, issued in sorted(states, reverse=True):
            furthest = min(end, position + port)
            if stream.packet_locked:
                furthest = min(furthest, (position // stream.size + 1) * stream.size)
            for received in range(furthest, position - 1, -1):
                live = stream.payload_arrived(received) - issued * stream.payload
                if live > capacity:
                    continue
                metadata = max(0, tick - metadata_ready) * metadata_port
                can_issue = (
                    received >= (issued + 1) * stream.size
                    and tick >= releases[issued]
                    and metadata >= (issued + 1) * stream.side
                )
                step = (position, issued, received - position, live)
                if can_issue:
                    destination = (received, issued + 1)
                    next_states.setdefault(destination, step)
                    if issued + 1 == stream.packets:
                        history.append(next_states)
                        return recover(history, destination)
                next_states.setdefault((received, issued), step)
        history.append(next_states)
        states = next_states.keys()
    raise AssertionError("Finite stream did not reach its last issue")


def recover(history, state):
    trace = []
    for tick in range(len(history), 0, -1):
        position, issued, read, live = history[tick - 1][state]
        trace.append(dict(tick=tick, read=read, payload_before_issue=live, issues=state[1] - issued))
        state = (position, issued)
    assert state == (0, 0)
    return list(reversed(trace))


def validate(trace, stream, port, slots, releases, metadata_port, metadata_ready):
    """Check witness conservation and feasibility independently of search state."""
    read = issued = 0
    for step in trace:
        advance, tick = step["read"], step["tick"]
        assert 0 <= advance <= port
        if advance and stream.packet_locked:
            assert read // stream.size == (read + advance - 1) // stream.size
        read += advance
        tails = [min(stream.payload, max(0, read - i * stream.size - stream.inline))
                 for i in range(issued, stream.packets)]
        assert step["payload_before_issue"] == sum(tails) <= slots * stream.payload
        assert step["issues"] in (0, 1)
        if step["issues"]:
            assert tails[0] == stream.payload and tick >= releases[issued]
            assert max(0, tick - metadata_ready) * metadata_port >= (issued + 1) * stream.side
            issued += 1
    assert issued == stream.packets and read == stream.packets * stream.size


def checked(stream, slots, releases, *, port=256, metadata_port=3, metadata_ready=0):
    trace = earliest(stream, port, slots, releases, metadata_port, metadata_ready)
    validate(trace, stream, port, slots, releases, metadata_port, metadata_ready)
    return dict(last_issue=len(trace), staging=slots * stream.payload,
                metadata_capacity=stream.packets * (stream.inline + stream.side),
                read_bytes=stream.packets * stream.size,
                metadata_read_bytes=stream.packets * stream.side, trace=trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", action="store_true", help="Include each exact witness")
    args = parser.parse_args()
    formats = (
        Stream("bf16", 6, 256),
        Stream("e4m3_packet_locked", 3, 256, inline=3, packet_locked=True),
        Stream("e4m3_contiguous", 3, 256, inline=3),
        Stream("e4m3_side_scale", 3, 256, side=3),
    )
    expected = {
        (1, 0): (6, 6, 5, 3),
        (2, 0): (6, 6, 4, 3),
        (1, 2): (6, 6, 5, 5),
        (2, 2): (6, 6, 4, 5),
    }
    for slots, delay in product((1, 2), (0, 2)):
        results = [checked(stream, slots, (1,) * stream.packets, metadata_ready=delay)
                   for stream in formats]
        assert tuple(result["last_issue"] for result in results) == expected[slots, delay]
        for stream, result in zip(formats, results, strict=True):
            if not args.trace:
                del result["trace"]
            print(json.dumps(dict(format=stream.name, slots=slots, scale_delay=delay, **result)))
    # An external row-level prerequisite blocks both modes until the same tick.
    # Staging still limits how many can issue subsequently.
    for stream in formats:
        result = checked(stream, 2, (6,) * stream.packets)
        assert result["last_issue"] >= 6 + stream.packets - 1
        print(json.dumps(dict(format=stream.name, common_release=6, last_issue=result["last_issue"])))


if __name__ == "__main__":
    main()
