"""Audit exact slot reuse on a fixed matrix request stream."""

import json
from heapq import heappop, heappush
from itertools import product
from math import ceil
from random import Random

from audit_ltx_streamed_inverse_service import replay, request_plan
from inverse_state_schedule import FLOAT, evaluate, expression, f32
from ltx_banked_lowering_schedule import RHS_BYTES


ROW_SERVICE = (2, 2, 4, 2)
TILES = 8
PANELS = 8
VECTOR_BYTES = 512


def timeline(batches, *, reuse, include_commits=False):
    """Emit the actual first-stage writes and second-stage reservations."""
    matrix = horizontal = vertical = link = receiver = 0
    release = {}
    retirements = []
    min_slack = None
    finished_panels = [0] * TILES
    events = []
    for batch, (count, requests) in enumerate(batches):
        assert count == TILES
        while retirements:
            matrix = max(matrix, heappop(retirements))
        for prepared, miss, mark in requests:
            matrix = max(matrix, prepared) + 1 + ceil(RHS_BYTES / 4096) * miss
            if mark is None:
                continue
            tile, plane = mark
            row, column = divmod(plane, 4)
            key = batch, tile
            start = max(matrix, horizontal)
            if column == 0 and row > 0:
                slack = start - release[key]
                if min_slack is None or slack < min_slack:
                    min_slack = slack
                if reuse:
                    start = max(start, release[key])
            if column == 3 and not reuse:
                start = max(start, release.get(key, 0) - 1)
            matrix = start
            horizontal = start + 1
            if column == 0:
                events.append((key, row, "open", start))
            if column != 3:
                continue

            vertical_start = max(horizontal, vertical)
            vertical = vertical_start + ROW_SERVICE[row]
            release[key] = vertical
            if include_commits:
                events.append((key, row, "commit", horizontal))
            events.append((key, row, "release", vertical))
            if row >= 2:
                link = max(link, vertical) + 8
            if row == 3:
                heappush(retirements, link)
                finished_panels[tile] += 1
                if finished_panels[tile] == PANELS:
                    receiver = max(receiver, link) + 12 * PANELS + 4
    return dict(end=link, norm=receiver, min_slack=min_slack), events


def roundtrip(planes, events):
    nodes, sinks = expression("horizontal")
    by_tile = {}
    for key, row, kind, tick in sorted(events, key=lambda e: (e[3], e[2] == "open")):
        work, spatial = by_tile.setdefault(key, ([None, None], [None] * 4))
        if kind == "open":
            assert work == [None, None], (key, row, tick)
            a, b, c, d = planes[key][4 * row:4 * row + 4]
            work[:] = f32(f32(a + b) + c), f32(f32(b + -c) + -d)
        else:
            assert None not in work, (key, row, tick)
            for x, value in enumerate(work):
                if row == 0:
                    spatial[x] = value
                elif row == 1:
                    spatial[x] = f32(spatial[x] + value)
                    spatial[x + 2] = value
                elif row == 2:
                    spatial[x] = f32(spatial[x] + value)
                    spatial[x + 2] = f32(spatial[x + 2] + -value)
                else:
                    spatial[x + 2] = f32(spatial[x + 2] + -value)
            work[:] = [None, None]
            if row == 3:
                assert list(map(FLOAT.pack, spatial)) == list(
                    map(FLOAT.pack, evaluate(planes[key], nodes, sinks))
                )


def close_sweep(openings, *, extra_service=0, branch_read=None):
    """Run one burst through a FIFO vector consumer and check address lifetimes."""
    queue = list(range(TILES))
    tick = extra_service
    observed = []
    while queue:
        tile = queue.pop(0)
        tick = max(tick, tile + 1) + 4
        last_read = tick
        if branch_read is not None and tile == TILES - 1:
            last_read = max(last_read, branch_read)
        observed.append(last_read)
    return dict(releases=observed, conflicts=[
        tile for tile, (open_tick, last_read) in enumerate(zip(openings, observed, strict=True))
        if open_tick < last_read
    ])


def main():
    order, axis = "weight-major/8", "horizontal32"
    batches, loads, _, _ = request_plan(1024, PANELS, 1, order, axis)
    archived = replay(1024, PANELS, 1, order, axis, "stream", 36 * 1024, 1, 4, "dedicated")
    baseline, old_events = timeline(batches, reuse=False)
    aliased, new_events = timeline(batches, reuse=True)
    assert baseline["end"] == archived["end"] and baseline["norm"] == archived["norm"]
    assert old_events == new_events
    assert loads == 1536 and aliased["norm"] <= 29356 and aliased["min_slack"] >= 70
    assert TILES * 7 * VECTOR_BYTES == 28 * 1024
    rng = Random(53)
    planes = {key: [f32(rng.uniform(-1, 1) * 2 ** rng.randrange(-8, 8))
                    for _ in range(16)] for key in product(range(PANELS), range(TILES))}
    roundtrip(planes, new_events)
    negative = close_sweep(range(8, 16))
    assert negative["releases"][-1] == 33 and negative["conflicts"]
    dense = close_sweep(range(24, 32))
    slack = close_sweep(range(26, 34))
    branch = close_sweep(range(26, 34), branch_read=34)
    contention = close_sweep(range(26, 34), extra_service=2)
    assert dense["conflicts"] == [7] and not slack["conflicts"]
    assert branch["conflicts"] == contention["conflicts"] == [7]
    print(json.dumps(dict(baseline=baseline, alias=aliased, rhs_loads=loads,
                          negative=negative, dense=dense, slack=slack,
                          branch=branch, contention=contention,
                          fp32_scalar_vectors=len(planes)), indent=4))


if __name__ == "__main__":
    main()
