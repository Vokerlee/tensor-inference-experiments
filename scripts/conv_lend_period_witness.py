"""Extract exact repeating lending schedules and compare resource bounds."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from conv_lend_link_slots import ROOT, controls, evaluate


PROTOCOL = ROOT / "data/conv-lend-period-witness-20261216/protocol.json"


def signature(event, relative):
    return event.kind, event.duration, tuple((source - relative, lag) for source, lag in event.parents)


def token_time(event, ticks):
    return ticks if event.kind in ("F", "R") else event.duration


def allocation_check(events, starts, released, period, calendar, ticks):
    queues = {"F": [], "R": []}
    by_slot = {}
    for event, start, ready in zip(events, starts, released, strict=True):
        if event.kind not in queues:
            continue
        stamp = start % period
        if stamp % ticks or stamp in by_slot:
            return False
        by_slot[stamp] = event.kind
        queues[event.kind].append((stamp, ready + stamp - start))
    for queue in queues.values():
        queue.sort()
        queue.append((queue[0][0] + period, queue[0][1] + period))
    heads = {"F": 0, "R": 0}
    for stamp in range(0, period, ticks):
        owner = calendar[stamp // ticks % len(calendar)]
        other = "R" if owner == "F" else "F"
        chosen = next((kind for kind in (owner, other) if queues[kind][heads[kind]][1] <= stamp), None)
        if chosen != by_slot.get(stamp):
            return False
        if chosen is not None:
            if queues[chosen][heads[chosen]][0] != stamp:
                return False
            heads[chosen] += 1
    return True


def certify(program, bounds, ends, calendar, ticks):
    before, begin, end = bounds
    count = end - begin
    if begin - before != count:
        return None
    period = ends[end - 1] - ends[begin - 1]
    if period <= 0 or period % (ticks * len(calendar)):
        return None
    events = program.events[begin:end]
    if any(signature(a, begin) != signature(b, before) for a, b in zip(events, program.events[before:begin], strict=True)):
        return None
    if any(a - b != period for a, b in zip(ends[begin:end], ends[before:begin], strict=True)):
        return None
    durations = [token_time(event, ticks) for event in events]
    origin = ends[begin - 1] // period * period
    starts = [finish - duration - origin for finish, duration in zip(ends[begin:end], durations, strict=True)]
    freed = []
    for event, start in zip(events, starts, strict=True):
        available = []
        for source, lag in event.parents:
            wraps, slot = divmod(source - begin, count)
            available.append(starts[slot] + durations[slot] + wraps * period + lag)
        if not available:
            return None
        t = max(available)
        if t > start or (event.kind not in ("F", "R") and t != start):
            return None
        freed.append(t)
    if not allocation_check(events, starts, freed, period, calendar, ticks):
        return None
    work = Counter()
    for event, duration in zip(events, durations, strict=True):
        work["link" if event.kind in ("F", "R") else event.kind] += duration
    lower = max(work.values())
    assert lower <= period
    return {"period": period, "floor": lower, "resources": sorted(kind for kind, work in work.items() if work == lower),
            "starts": starts}


def find(program, ends, spec, calendar):
    ticks = spec["token_ticks"]
    last_tile = spec["tile_count"]
    n = spec["tiles_per_input_pattern"]
    for blocks in range(1, spec["max_patterns_per_witness"] + 1):
        k = blocks * n
        for tail in spec["tail_guards_tiles"]:
            endpoint = last_tile - tail
            if endpoint < 2 * k:
                continue
            boundaries = tuple(program.tile_boundaries[index] for index in (endpoint - 2 * k, endpoint - k, endpoint))
            witness = certify(program, boundaries, ends, calendar, ticks)
            if witness is not None:
                return witness | {"patterns": blocks, "end_tile": endpoint}
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    spec = json.loads(raw)
    totals = Counter()
    data = []
    for setup, program, _ in controls(spec):
        for calendar in spec["calendars"]:
            completed, _, _ = evaluate(program, calendar, spec["token_ticks"], lending=True)
            result = find(program, completed, spec, calendar)
            key = f"{calendar}/{setup[-1]}"
            totals[key + "/certified"] += result is not None
            totals[key + "/at_floor"] += result is not None and result["period"] == result["floor"]
            totals[key + "/interior"] += result is not None and result["end_tile"] < spec["tile_count"]
            data.append({"setup": list(setup), "calendar": calendar, "certificate": result})
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"protocol_sha256": sha256(raw).hexdigest(), "cases": data, "totals": totals}
    (args.output / "summary.json.gz").write_bytes(gzip.compress(json.dumps(report, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"cases": len(data), "totals": totals}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
