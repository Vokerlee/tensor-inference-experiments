"""Verify repeated schedule offsets, ready intervals and exact resource bounds."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
from itertools import product
import json
from pathlib import Path

from conv_lend_period_witness import PROTOCOL, controls


def periodic_input(program, tiles, count):
    begin = program.tile_boundaries[tiles - count]
    previous = program.tile_boundaries[tiles - 2 * count]
    length = program.tile_boundaries[tiles] - begin
    assert begin - previous == length
    templates = []
    for event_id in range(begin, begin + length):
        event = program.events[event_id]
        past = program.events[event_id - length]
        assert event.kind == past.kind and event.duration == past.duration
        assert sorted(event.parents) == sorted((source + length, lag) for source, lag in past.parents)
        parents = []
        for source, lag in event.parents:
            generation, edge = divmod(source - begin, length)
            parents.append((edge, -generation, lag))
        templates.append((event.kind, event.duration, parents))
    return templates


def check(program, witness, spec, calendar):
    count = witness["patterns"]
    assert 1 <= count <= spec["max_patterns_per_witness"]
    end_tile = witness["end_tile"]
    tiles = count * spec["tiles_per_input_pattern"]
    assert spec["tile_count"] - end_tile in spec["tail_guards_tiles"] and end_tile >= 2 * tiles
    window = periodic_input(program, end_tile, tiles)
    ticks = spec["token_ticks"]
    period = witness["period"]
    assert period > 0 and period % (ticks * len(calendar)) == 0
    starts = witness["starts"]
    assert len(window) == len(starts)
    finishes = [start + (ticks if kind in ("F", "R") else duration)
                for start, (kind, duration, _) in zip(starts, window, strict=True)]

    occupancy = {}
    eligible = defaultdict(set)
    costs = Counter()
    for i, (kind, duration, parents) in enumerate(window):
        assert parents
        arrival = max(finishes[src] - generations * period + lag for src, generations, lag in parents)
        if kind not in ("F", "R"):
            assert starts[i] == arrival
            costs[kind] += duration
            continue
        assert starts[i] % ticks == 0 and arrival <= starts[i]
        offset = starts[i] % period
        assert offset not in occupancy
        occupancy[offset] = kind
        for instant in range(-(-arrival // ticks) * ticks, starts[i] + 1, ticks):
            eligible[instant % period].add(kind)
        costs["link"] += ticks
    for slot in range(period // ticks):
        at = slot * ticks
        choices = eligible[at]
        owner = calendar[slot % len(calendar)]
        if owner in choices:
            assert occupancy[at] == owner
        elif choices:
            assert len(choices) == 1 and occupancy[at] in choices
        else:
            assert at not in occupancy
    lower = max(costs.values())
    assert witness["floor"] == lower <= period
    assert witness["resources"] == sorted(kind for kind, work in costs.items() if work == lower)
    return len(window)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    directory = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    spec = json.loads(raw)
    result = json.loads(gzip.decompress((directory / "summary.json.gz").read_bytes()))
    assert result["protocol_sha256"] == sha256(raw).hexdigest()
    expected = ((setup, program, calendar) for setup, program, _ in controls(spec) for calendar in spec["calendars"])
    totals = Counter()
    nodes = found = 0
    for (setup, program, calendar), archive in zip(expected, result["cases"], strict=True):
        assert archive["setup"] == list(setup) and archive["calendar"] == calendar
        witness = archive["certificate"]
        tag = f"{calendar}/{setup[-1]}"
        totals[tag + "/certified"] += witness is not None
        totals[tag + "/at_floor"] += witness is not None and witness["period"] == witness["floor"]
        totals[tag + "/interior"] += witness is not None and witness["end_tile"] < spec["tile_count"]
        if witness is not None:
            nodes += check(program, witness, spec, calendar)
            found += 1
    assert result["totals"] == totals
    report = {"counts": {"service_settings": len(result["cases"]), "verified_schedules": found,
                         "periodic_events": nodes}, "totals": totals}
    (directory / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["counts"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
