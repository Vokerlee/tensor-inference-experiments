"""Verify token ownership, event-wise domination and finite storage leases."""

import argparse
from collections import Counter, deque
from hashlib import sha256
from heapq import heappop, heappush
from itertools import product
import gzip
import json
from pathlib import Path

from conv_link_event_program import dependencies
from conv_lend_link_slots import PROTOCOL, ROOT, controls


def replay(program, calendar, ticks, lending):
    work = program.events
    descendants = dependencies(program)
    left = [len(item.parents) for item in work]
    ready_at, ends = [0] * len(work), [-1] * len(work)
    queue, alive = [], len(work)
    waiting = {key: deque() for key in "FR"}
    borrowed = dict(F=0, R=0)
    for event, val in enumerate(left):
        if not val:
            heappush(queue, (0, False, event))
    free_link, transmitted = 0, 0
    while alive:
        link_ready = free_link if any(waiting.values()) else 10**12
        release = queue[0][0] if queue else 10**12
        time = min(release, link_ready)
        assert time < 10**12
        while queue and queue[0][0] == time:
            _, done, event = heappop(queue)
            if done:
                assert ends[event] == -1
                ends[event] = time
                alive -= 1
                for child, lag in descendants[event]:
                    left[child] -= 1
                    ready_at[child] = max(ready_at[child], time + lag)
                    if not left[child]:
                        heappush(queue, (ready_at[child], False, child))
            else:
                stage = work[event]
                if stage.kind in waiting:
                    waiting[stage.kind].append(event)
                    free_link = max(free_link, -(-time // ticks) * ticks)
                else:
                    heappush(queue, (time + stage.duration, True, event))
        if time == free_link and any(waiting.values()):
            owner = calendar[time // ticks % len(calendar)]
            other, = set(waiting) - {owner}
            choice = owner if waiting[owner] else other if lending and waiting[other] else None
            free_link += ticks
            if choice:
                heappush(queue, (free_link, True, waiting[choice].popleft()))
                borrowed[choice] += choice != owner
                transmitted += 1
    assert transmitted == sum(item.kind in ("F", "R") for item in work)
    return ends, borrowed, -(-max(ends) // ticks) - transmitted


def check_storage(program, trace, capacity, raw_slots):
    ledger = Counter()
    for begin, end in program.arena_leases:
        assert trace[begin] <= trace[end]
        ledger[trace[begin]] += 512
        ledger[trace[end]] -= 512
    amount = 0
    for when in sorted(ledger):
        amount += ledger[when]
        assert 0 <= amount <= capacity
    assert amount == 0
    raw = Counter()
    for writer, release in program.input_leases:
        raw[trace[writer] - program.events[writer].duration] += 1
        raw[trace[release]] -= 1
    amount = 0
    for stamp in sorted(raw):
        amount += raw[stamp]
        assert 0 <= amount <= raw_slots
    assert amount == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    spec = json.loads(raw)
    raw_slots = json.loads((ROOT / spec["link_protocol"]).read_bytes())["raw_slots"]
    report = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(raw).hexdigest()
    totals = Counter()
    pairs = events = 0
    for (setup, program, rates), stored in zip(controls(spec), report["cases"], strict=True):
        assert stored["setup"] == list(setup) and stored["events"] == len(program.events)
        for (cal, ticks), result in zip(product(spec["calendars"], rates), stored["results"], strict=True):
            assert (cal, ticks) == (result["calendar"], result["ticks"])
            fixed, fixed_counts, fixed_empty = replay(program, cal, ticks, False)
            lend, lend_counts, lend_empty = replay(program, cal, ticks, True)
            assert all(a <= b for a, b in zip(lend, fixed, strict=True))
            for label, timeline, counts, idle in (("fixed", fixed, fixed_counts, fixed_empty), ("lending", lend, lend_counts, lend_empty)):
                check_storage(program, timeline, setup[-2], raw_slots)
                early = timeline[program.faces[0][0]]
                endpoints = [timeline[program.faces[n - 1][-1]] for n in spec["checkpoints"]]
                assert result[label] == {"first": early, "checkpoints": endpoints, "borrowed": counts, "idle": idle}
            label = f"{cal}/{setup[-1]}"
            totals[label + "/faster"] += lend[program.faces[-1][-1]] < fixed[program.faces[-1][-1]]
            totals[label + "/first_faster"] += lend[program.faces[0][0]] < fixed[program.faces[0][0]]
            totals[label + "/borrowed_feed"] += lend_counts["F"]
            totals[label + "/borrowed_return"] += lend_counts["R"]
            pairs += 1
            events += len(program.events)
    assert totals == report["totals"]
    audit = {"counts": {"paired_paths": pairs, "eventwise_checks": events, "programs": len(report["cases"])}, "totals": totals}
    (target / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps(audit["counts"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
