"""Compare a reserved calendar with single-token lending on the same program."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from heapq import heappop, heappush
from itertools import product
import json
from pathlib import Path

from conv_link_event_program import compile_stream, dependencies
from conv_supported_release_service import ROOT, loaded


PROTOCOL = ROOT / "data/conv-lend-link-slots-20261216/protocol.json"


def evaluate(program, calendar, ticks, lending):
    events = program.events
    followers = dependencies(program)
    outstanding = [len(event.parents) for event in events]
    release = [0] * len(events)
    end = [-1] * len(events)
    pending = {kind: [] for kind in ("F", "R")}
    ready = []
    for index, count in enumerate(outstanding):
        if not count:
            heappush(ready, (0, index))

    def commit(event, stamp):
        end[event] = stamp
        for node, lag in followers[event]:
            outstanding[node] -= 1
            release[node] = max(release[node], stamp + lag)
            if not outstanding[node]:
                heappush(ready, (release[node], node))

    cursor, borrowed, tokens = 0, Counter(F=0, R=0), 0
    while ready or any(pending.values()):
        if not any(pending.values()):
            # There are no link requests to serve before the next release.
            next_slot = -(-ready[0][0] // ticks)
            cursor = max(cursor, next_slot)
        t = cursor * ticks
        while ready and ready[0][0] <= t:
            released, index = heappop(ready)
            item = events[index]
            if item.kind in pending:
                pending[item.kind].append(index)
            else:
                commit(index, released + item.duration)
        if not ready and not any(pending.values()):
            break
        owner = calendar[cursor % len(calendar)]
        other = "R" if owner == "F" else "F"
        if pending[owner]:
            commit(pending[owner].pop(0), t + ticks)
            tokens += 1
        elif lending and pending[other]:
            commit(pending[other].pop(0), t + ticks)
            borrowed[other] += 1
            tokens += 1
        # A non-link completion may have become known at a time between
        # the current and next link boundary. Event releases retain that time.
        cursor += 1
    assert all(finish >= 0 for finish in end)
    assert max(end) == end[program.faces[-1][-1]]
    return end, dict(borrowed), -(-max(end) // ticks) - tokens


def record(program, ends, borrowed, idle, checkpoints):
    return {"first": ends[program.faces[0][0]],
            "checkpoints": [ends[program.faces[count - 1][-1]] for count in checkpoints],
            "borrowed": borrowed, "idle": idle}


def controls(spec):
    model = json.loads((ROOT / spec["link_protocol"]).read_bytes())
    parent = json.loads((ROOT / model["supported_protocol"]).read_bytes())
    groups, raw_rates = loaded(parent)
    scale = parent["time_scale"]
    for group in groups:
        for raw, capacity, mode in product(raw_rates, model["result_bytes"], spec["modes"]):
            rate = tuple(value if i == 2 else value * scale for i, value in enumerate(raw))
            inputs = [row["key"] for row in group], group[0]["family"], list(rate), capacity, mode
            yield inputs, compile_stream(group, mode, spec["tile_count"], capacity, rate, model), model["token_ticks"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    raw = PROTOCOL.read_bytes()
    spec = json.loads(raw)
    cases, totals = [], Counter()
    for setup, program, token_ticks in controls(spec):
        results = []
        for calendar, ticks in product(spec["calendars"], token_ticks):
            rows, event_ends = [], []
            for lends in (False, True):
                values, borrowed, idle = evaluate(program, calendar, ticks, lends)
                event_ends.append(values)
                rows.append(record(program, values, borrowed, idle, spec["checkpoints"]))
            base, advanced = event_ends
            assert all(b <= a for a, b in zip(base, advanced, strict=True))
            pair = rows[0], rows[1]
            label = f"{calendar}/{setup[-1]}"
            totals[label + "/faster"] += pair[1]["checkpoints"][-1] < pair[0]["checkpoints"][-1]
            totals[label + "/first_faster"] += pair[1]["first"] < pair[0]["first"]
            totals[label + "/borrowed_feed"] += pair[1]["borrowed"]["F"]
            totals[label + "/borrowed_return"] += pair[1]["borrowed"]["R"]
            results.append({"calendar": calendar, "ticks": ticks, "fixed": pair[0], "lending": pair[1]})
        cases.append({"setup": list(setup), "events": len(program.events), "results": results})
    target.mkdir(parents=True, exist_ok=False)
    report = {"protocol_sha256": sha256(raw).hexdigest(), "cases": cases, "totals": totals}
    (target / "summary.json.gz").write_bytes(gzip.compress(json.dumps(report, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"programs": len(cases)}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
