"""Replay a finite producer, a separable inverse and its LTX receiver."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
from heapq import heappop, heappush
from itertools import product
import json
from math import ceil
from pathlib import Path
from zipfile import ZipFile

from inverse_state_schedule import AXIS, COLUMNS, RASTER, evaluate, expression, f32
from ltx_banked_lowering_schedule import (
    MODES, RHS_BYTES, ROOT, feed, load_ledger, matrix_requests, matrix_trace,
    norm_completion, packet_groups, peak, service,
)
from receiver_service_admission import Plane, inverse_credit_gate


BASE = ROOT / "reports" / "statistics"
TIMING = BASE / "2026-12-17-ltx-banked-lowering-schedule"
PRECISION = BASE / "2026-12-17-ltx-inverse-state-schedule"
VEC = 512
ORDERS = ("tile-major", "panel-major", *(f"weight-major/{n}" for n in (1, 2, 4, 8)))
CAPS = (2**14, 2**15, 36 * 1024, 2**16, 2**21)
AXES = {"horizontal32": RASTER, "vertical32": COLUMNS}
RECORDS = {"stream": 9 * VEC, "barrier": 20 * VEC}


def frozen(parent, member):
    source = (parent / "evidence.zip").read_bytes()
    digest = sha256(source).hexdigest()
    index = json.loads((parent / "index.json").read_bytes())
    assert any(row["archive"] == "evidence.zip" and row["sha256"] == digest
               for row in index["files"])
    with ZipFile(parent / "evidence.zip") as archive:
        return json.loads(gzip.decompress(archive.read(member))), digest


class Inverse:
    """Consume one complete plane/tick, with one finite handoff pair per tile."""

    def __init__(self, lanes, link_ticks, panels, share_receiver, norm_gate=None, updates_first=False,
                 handoff_pairs=None, handoff_ticks=0):
        self.horizontal_free = self.vertical_free = self.link_free = 0
        self.handoff = {}
        self.position = {}
        self.link_ticks = link_ticks
        self.receiver_ticks = 12 * panels + 4
        self.panels = panels
        self.share_receiver = share_receiver
        self.finished_panels = Counter()
        self.receiver_ready = []
        self.receiver_free = 0
        self.last_receiver = 0
        self.work = Counter()
        self.norm_gate = norm_gate
        self.updates_first = updates_first
        self.pair_releases = None if handoff_pairs is None else [0] * handoff_pairs
        assert handoff_pairs is None or handoff_pairs > 0 and norm_gate is None
        self.handoff_ticks = handoff_ticks
        self.gate_stats = Counter()
        self.max_wait = 0
        self.vertical_cost = tuple(max(copies, ceil(adds / lanes))
                                   for adds, copies in ((0, 2), (2, 2), (4, 0), (2, 0)))

    def drain_ready_receivers(self, next_release, decide=None):
        while self.receiver_ready and self.receiver_ready[0] <= max(next_release, self.vertical_free):
            release = self.receiver_ready[0]
            start = max(release, self.vertical_free)
            if self.updates_first and start + self.receiver_ticks > next_release:
                break
            observation_ticks = 0
            if decide is not None:
                timeout = release + self.norm_gate[1]
                if start >= timeout:
                    self.gate_stats["age_override"] += 1
                else:
                    decision = decide(release)
                    self.gate_stats["tests"] += 1
                    self.gate_stats["descriptors"] += decision.reads
                    self.gate_stats[decision.reason] += 1
                    if decision.allowed:
                        self.gate_stats["admit"] += 1
                        observation_ticks = self.norm_gate[2]
                    elif timeout <= max(next_release, self.vertical_free):
                        start = max(start, timeout)
                        self.gate_stats["age_override"] += 1
                    else:
                        self.gate_stats["defer"] += 1
                        break
            heappop(self.receiver_ready)
            self.max_wait = max(self.max_wait, start - release)
            self.vertical_free = start + self.receiver_ticks + observation_ticks
            self.last_receiver = self.vertical_free

    def accept(self, tile, position, release, future=None):
        assert self.position.get(tile, 0) == position
        self.position[tile] = position + 1
        row, column = divmod(position, 4)
        accept = max(release, self.horizontal_free)
        input_ticks = 1
        if column == 3:
            # The final horizontal update writes the handoff at its end.
            # It may run in the last tick of the old pair's vertical read.
            pair_free = (self.handoff.get(tile, 0) if self.pair_releases is None
                         else heappop(self.pair_releases))
            input_ticks += self.handoff_ticks
            accept = max(accept, pair_free - input_ticks)
        self.horizontal_free = accept + input_ticks
        self.work["horizontal_adds"] += (0, 1, 2, 1)[column]
        self.work["horizontal_copies"] += int(column < 2)
        if column != 3:
            return accept, None
        ready = self.horizontal_free
        if self.share_receiver:
            if self.norm_gate is None:
                self.drain_ready_receivers(ready)
            else:
                assert future is not None
                planes, last = future
                batch = tile[0]
                pending = {t: self.handoff[batch, t] for t in range(8) if (batch, t) in self.handoff}

                def decide(release):
                    args = (
                        accept, ready, last, pending, planes[last], self.vertical_free,
                        release, self.receiver_ticks + self.norm_gate[2], planes, len(planes),
                    )
                    decision = inverse_credit_gate(*args, self.norm_gate[0], self.vertical_cost)
                    if decision.allowed:
                        # The probe uses a short horizon. The audit reruns the
                        # rest of the counterfactual through this batch.
                        check = inverse_credit_gate(*args, len(planes), self.vertical_cost, recovery=False)
                        assert check.allowed
                    return decision

                self.drain_ready_receivers(ready, decide)
        adds, copies = (0, 2, 4, 2)[row], (2, 2, 0, 0)[row]
        self.work["vertical_adds"] += adds
        self.work["vertical_copies"] += copies
        self.vertical_free = max(ready, self.vertical_free) + self.vertical_cost[row]
        self.handoff[tile] = self.vertical_free
        if self.pair_releases is not None:
            heappush(self.pair_releases, self.vertical_free)
        if row >= 2:
            self.link_free = max(self.link_free, self.vertical_free) + self.link_ticks * 2
        if row != 3:
            return accept, None
        self.finished_panels[tile[1]] += 1
        if self.finished_panels[tile[1]] == self.panels:
            if self.share_receiver:
                heappush(self.receiver_ready, self.link_free)
            else:
                self.receiver_free = max(self.receiver_free, self.link_free) + self.receiver_ticks
                self.last_receiver = self.receiver_free
        return accept, self.link_free

    def flush(self):
        if self.share_receiver:
            self.drain_ready_receivers(float("inf"))
        assert len(self.finished_panels) == 8
        assert all(count == self.panels for count in self.finished_panels.values())
        assert all(count == 16 for count in self.position.values())


def request_plan(channels, panels, pitch, order, axis):
    key = (MODES[1], "aligned", "split", 1, pitch)
    batches, misses, _, slots, packets = matrix_requests(key, channels, panels, order, AXES[axis])
    return batches, misses, slots, packets


def plane_calendar(requests, issue_ticks, rhs_ticks):
    """Collapse each announced group of issues to one completion frontier."""
    plan = []
    earliest = duration = 0
    for prepared, miss, mark in requests:
        ticks = issue_ticks + rhs_ticks * miss
        earliest = max(prepared, earliest) + ticks
        duration += ticks
        if mark is not None:
            plan.append(Plane(*mark, earliest, duration))
            earliest = duration = 0
    assert duration == 0
    return plan


@lru_cache(maxsize=2048)
def replay(channels, panels, pitch, order, axis, style, cap, matrix_ticks, link_ticks, receiver, norm_gate=None,
           handoff="named", handoff_ticks=0):
    batches, misses, slots, packets = request_plan(channels, panels, pitch, order, axis)
    record = RECORDS[style]
    credits = cap // record
    if max(count for count, _ in batches) > credits:
        return None
    assert norm_gate is None or (style == "stream" and receiver == "shared")
    assert handoff in ("named", "pooled")
    assert handoff == "named" or (style == "stream" and norm_gate is None)
    assert handoff_ticks == 0 or handoff == "pooled" and handoff_ticks > 0
    engine = Inverse(1, link_ticks, panels, receiver in ("shared", "updates-first"), norm_gate,
                     updates_first=receiver == "updates-first", handoff_pairs=credits if handoff == "pooled" else None,
                     handoff_ticks=handoff_ticks)
    rhs_ticks = ceil(RHS_BYTES / 4096)
    tick = blocked = cap_wait = 0
    issued = 0
    retire = []
    lifetimes = []
    panel_last = 0
    for batch, (count, requests) in enumerate(batches):
        forecasts = plane_calendar(requests, matrix_ticks, rhs_ticks) if norm_gate is not None else None
        mark_index = 0
        live = set()
        while retire and (retire[0] <= tick or len(retire) + count > credits):
            end = heappop(retire)
            cap_wait += max(0, end - tick)
            tick = max(tick, end)
        launch = tick
        for prepared, miss, mark in requests:
            tick = max(prepared, tick) + matrix_ticks + rhs_ticks * miss
            issued += 1
            if mark is None:
                continue
            tile, position = mark
            live.add(tile)
            token = (batch, tile)
            if style == "stream":
                future = None if forecasts is None else (forecasts, mark_index)
                if forecasts is not None:
                    assert forecasts[mark_index][:2] == mark
                    mark_index += 1
                accepted, end = engine.accept(token, position, tick, future)
                blocked += accepted - tick
                tick = accepted
            elif position == 15:
                for plane in range(16):
                    _, end = engine.accept(token, plane, tick)
            else:
                end = None
            if position == 15:
                assert end is not None
                heappush(retire, end)
                lifetimes.append((launch, end, record))
                panel_last = max(end, panel_last)
        assert len(live) == count
        assert forecasts is None or mark_index == len(forecasts)
    engine.flush()
    assert issued == panels * packets
    assert engine.work == dict(horizontal_adds=16*8*panels, horizontal_copies=8*8*panels,
                               vertical_adds=8*8*panels, vertical_copies=4*8*panels)
    high = peak(lifetimes)
    assert high <= cap and engine.last_receiver >= panel_last
    guarded = dict(gate=dict(engine.gate_stats), max_receiver_wait=engine.max_wait) if norm_gate is not None else {}
    return dict(order=order, end=panel_last, norm=engine.last_receiver, rhs_loads=misses,
                rhs_slots=slots, issues=issued, result_peak=high, result_record=record,
                blocked=blocked, cap_wait=cap_wait, inverse_adds=24*8*panels,
                inverse_copies=12*8*panels, return_bytes=4*8*panels*VEC, **guarded)


def controls():
    horizontal, vertical = expression("horizontal"), expression("vertical")
    assert len(horizontal[0]) == len(vertical[0]) == 24
    for leaf in RASTER:
        plane = [float(index == leaf) for index in RASTER]
        expected = tuple(AXIS[y][leaf // 4] * AXIS[x][leaf % 4] for y, x in product(range(2), repeat=2))
        assert evaluate(plane, *horizontal) == evaluate(plane, *vertical) == expected

    # Transposing both the plane arrivals and output positions maps the row
    # program to the column program without changing parentheses.
    cases = 0
    distinct_orders = 0
    for values in product((0.0, 1.0, -1.0, 2.0**24, -(2.0**24)), repeat=4):
        plane = [values[(2*i + j*i + j) % 4] for i, j in product(range(4), repeat=2)]
        h = evaluate(plane, *horizontal)
        v = evaluate(plane, *vertical)
        a = evaluate([plane[i] for i in COLUMNS], *horizontal)
        assert v == (a[0], a[2], a[1], a[3])
        distinct_orders += h != v
        assert all(f32(value) == value for value in a)
        cases += 1
    assert distinct_orders

    # Contiguous one-plane/tick arrival, one dedicated vertical add/tick,
    # output link of one tick/vector and no downstream stalls.
    engine = Inverse(1, 1, 1, False)
    for group, plane in product(range(8), range(16)):
        accepted, end = engine.accept((0, group), plane, 16*group + plane)
        assert accepted == 16*group + plane
        assert end == (16*group + 20 if plane == 15 else None)
    engine.flush()
    assert engine.last_receiver >= engine.link_free
    return dict(basis=16, graph_orders=cases, differing_orders=distinct_orders, continuous_planes=128)


def options(channels, panels, pitch, axis, style, cap, matrix, link, receiver):
    return tuple(case for order in ORDERS if
                 (case := replay(channels, panels, pitch, order, axis, style, cap, matrix, link, receiver)) is not None)


def direct_options(item, cap, matrix, link, channels, panels):
    key = f"{matrix}/{link}/local"
    if str(cap) not in item["credit_series"][f"tile-major/{key}"]:
        feed_key = (MODES[0], "aligned", "split", 1, 1)
        values = {order: service(feed_key, channels, panels, order, matrix, link, "local", cap)
                  for order in ORDERS}
    else:
        values = {order: item["credit_series"][f"{order}/{key}"][str(cap)]
                  for order in ("panel-major", "tile-major")}
        values.update({f"weight-major/{size}": value
                       for size, value in item["reuse_series"][f"{key}/{cap}"].items()})
    for order, value in values.items():
        yield dict(order=order, end=value["last_spatial_group"], norm=norm_completion(value, panels),
                   issues=value["array_lhs_bytes"] // 256, rhs_loads=value["rhs_loads"],
                   result_peak=value["result_peak"], result_record=value["result_record"],
                   return_bytes=value["fp32_return_bytes"])


def summarize(members, quality, cut, denominator):
    metric = "norm" if cut == "norm2" else "end"
    def rank(row):
        return row[metric], row["rhs_loads"], row["order"]
    fastest = {}
    eligibility = Counter()
    chosen = Counter()
    for name, rows in members.items():
        fastest[name] = min(rows, key=rank)
    for row in quality:
        if cut not in row["reference"]:
            continue
        ranks = []
        for name, candidate in fastest.items():
            scheme = "direct" if name == "direct" else name.split("/")[0]
            if row["errors"][scheme][cut] * denominator**2 <= row["reference"][cut]:
                eligibility[name] += 1
                ranks.append((candidate[metric], candidate["rhs_loads"], name))
        chosen[min(ranks)[-1] if ranks else "none"] += 1
    same = {}
    for axis in AXES:
        barrier = {case["order"]: case for case in members[f"{axis}/barrier"]}
        stream = {case["order"]: case for case in members[f"{axis}/stream"]}
        assert barrier.keys() <= stream.keys()
        for order, rival in barrier.items():
            own = stream[order]
            for key in ("rhs_loads", "issues", "return_bytes", "inverse_adds", "inverse_copies"):
                assert rival[key] == own[key]
        bins = Counter("faster" if stream[key][metric] < value[metric] else
                       "slower" if stream[key][metric] > value[metric] else "tie"
                       for key, value in barrier.items())
        same[axis] = bins
    assert fastest["direct"]["return_bytes"] == fastest["horizontal32/stream"]["return_bytes"]
    return dict(best=fastest, chosen=chosen, eligibility=eligibility, same_order=same)


def run():
    timing, timing_sha = frozen(TIMING, "report.json.gz")
    precision, precision_sha = frozen(PRECISION, "schedule.json.gz")
    assert precision["precision"]["learned_parent"] == timing["quality_parent_sha256"]
    ledger = {row["operator"]: row for row in load_ledger()["operators"]}
    direct = {row["operator"]: row for row in timing["schedules"]
              if (row["mode"], row["layout"], row["ports"], row["write_gap"], row["prep_pitch"])
              == (MODES[0], "aligned", "split", 1, 1)}
    grouped = defaultdict(list)
    for row in precision["precision"]["records"]:
        grouped[row["operator"]].append(row)
    assert ledger.keys() == direct.keys() == grouped.keys()
    assert len(direct) == 45 and sum(map(len, grouped.values())) == 232
    records = []
    previous_shape = None
    operators = sorted(grouped, key=lambda op: (ledger[op]["channels"], ledger[op]["outputs"], op))
    for operator in operators:
        regions = grouped[operator]
        item = direct[operator]
        channels = ledger[operator]["channels"]
        spatial_vectors = item["series"]["tile-major/1/1/local"]["completed_spatial_vectors"]
        panels, remainder = divmod(spatial_vectors, 32)
        assert not remainder and panels == ceil(ledger[operator]["outputs"] / 128)
        assert all(row["channels"] == ledger[operator]["outputs"] for row in regions)
        shape = (channels, panels)
        if shape != previous_shape:
            for cache in (replay, service, matrix_trace, matrix_requests, feed, packet_groups):
                cache.cache_clear()
            print(f"Replaying {channels} input channels and {panels} output panels.", flush=True)
            previous_shape = shape
        expected = next(row["integer_partial_vectors"] for row in ledger[operator]["schemes"]
                        if row["scheme"] == MODES[1])
        for cap, pitch, matrix, link, receiver in product(CAPS, (1, 4), (1, 4), (1, 4), ("dedicated", "shared")):
            d_options = tuple(direct_options(item, cap, matrix, link, channels, panels))
            members = {f"{axis}/{style}": options(channels, panels, pitch, axis, style, cap, matrix, link, receiver)
                       for axis, style in product(AXES, RECORDS)}
            assert all(case["issues"] * len(regions) == expected
                       for choices in members.values() for case in choices)
            members["direct"] = d_options
            for cut in ("spatial", "norm2"):
                if cut == "norm2" and not any("norm2" in row["reference"] for row in regions):
                    continue
                denominator = 128
                comparison = summarize(members, regions, cut, denominator)
                records.append(dict(operator=operator, channels=channels, panels=panels, cap=cap,
                                    pitch=pitch, matrix=matrix, link=link, receiver=receiver,
                                    cut=cut, denominator=denominator, **comparison))
    return dict(parents=dict(timing=timing_sha, precision=precision_sha), records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    checks = controls()
    result = run()
    assert len(result["records"]) == (45 + 20) * len(CAPS) * 16
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(json.dumps(dict(controls=checks, **result), allow_nan=False).encode(), mtime=0))
    print(f"Verified inverse controls {checks} and {len(result['records'])} convolution receiver profiles.")


if __name__ == "__main__":
    main()
