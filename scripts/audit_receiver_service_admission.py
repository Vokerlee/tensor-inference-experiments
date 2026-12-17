"""Audit bounded normalization admission in two finite matrix/vector graphs."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from audit_learned_wan_rhs_scales import PROTOCOL, load, source_tiles
from audit_ltx_streamed_inverse_service import BASE, frozen, replay
from audit_wan_panel_batching import batch_visits, live_schedule
from audit_wan_partial_service import get_work
from ltx_banked_lowering_schedule import feed, matrix_requests, packet_groups
from receiver_service_admission import Plane, inverse_credit_gate, issue_credit_gate


LTX = BASE / "2026-12-18-ltx-streamed-inverse-service"
WAN = BASE / "2026-12-18-wan-panel-batching"
LTX_GATES = ((0, 64, 0), (8, 64, 0), (32, 64, 0), (32, 64, 1), (32, 16, 0))
WAN_GATES = ((0, 16, 0), (4, 16, 0), (4, 16, 1), (4, 4, 0))


def label(gate):
    return "/".join(map(str, gate))


def wan_parent():
    source = (WAN / "evidence.zip").read_bytes()
    digest = sha256(source).hexdigest()
    index = json.loads((WAN / "index.json").read_bytes())
    assert any(row["archive"] == "evidence.zip" and row["sha256"] == digest
               for row in index["files"])
    with ZipFile(WAN / "evidence.zip") as archive:
        return json.loads(archive.read("report.json"))["profiles"], digest


def credit_controls():
    checks = Counter()
    for gaps, first, duration, slots in product(product((1, 2, 4), repeat=3), range(5), range(1, 6), range(5)):
        times = [first]
        for gap in gaps:
            times.append(times[-1] + gap)
        feasible = sum(time <= duration for time in times) <= slots
        for horizon in range(4):
            decision = issue_credit_gate(0, duration, slots, first, gaps, len(times), horizon)
            assert feasible or not decision.allowed
            assert decision.reads <= horizon
            if horizon == 3:
                assert feasible == decision.allowed
            checks["credit_controls"] += 1
            checks["credit_conservative"] += feasible and not decision.allowed
    assert checks["credit_conservative"]
    return checks


def accept_times(planes, inserted, service, seed):
    """Literal completion trace for the current-row synthetic family."""
    finish = [seed + inserted + service[0], 0]
    h = t = 0
    v = finish[0]
    times = []
    for plane in planes[1:]:
        r, c = divmod(plane.number, 4)
        t += plane.duration
        t = max(t, plane.earliest)
        t = max(t, h)
        if c == 3:
            t = max(t, finish[plane.tile] - 1)
            v = max(t + 1, v) + service[r]
            finish[plane.tile] = v
        h = t + 1
        times.append(t)
    return times


def inverse_controls():
    checks = Counter()
    service = (2, 2, 4, 2)
    for stride, bias, receiver, style, seed in product((1, 2, 7), (0, 4, 11), (1, 4, 9), (0, 1), (0, 3)):
        events = (product(range(4, 16), range(2)) if style else
                  ((number, tile) for tile, number in product(range(2), range(4, 16))))
        planes = [Plane(0, 3, 0, 0)]
        for j, (number, tile) in enumerate(events):
            planes.append(Plane(tile, number, bias + (j // 4) * stride, stride))
        matrix_equal = accept_times(planes, 0, service, seed) == accept_times(planes, receiver, service, seed)
        for horizon in (0, 4, 8, 16, len(planes)):
            decision = inverse_credit_gate(0, 0, 0, {}, planes[0], seed, 0, receiver,
                                           planes, len(planes), horizon, service)
            assert matrix_equal or not decision.allowed
            assert decision.reads <= horizon
            if horizon == len(planes):
                assert matrix_equal == decision.allowed
            checks["inverse_controls"] += 1
            checks[decision.reason] += 1
    assert checks["handoff-delay"] and checks["recovered"]
    return checks


def ltx():
    parent, digest = frozen(LTX, "report.json.gz")
    trials = []
    prev = None
    rows = (row for row in parent["records"] if row["cut"] == "norm2" and row["receiver"] == "shared"
            and row["matrix"] == 1 and row["link"] == 4 and row["cap"] in (16384, 36864, 65536))
    for row in sorted(rows, key=lambda x: (x["channels"], x["panels"], x["operator"], x["cap"], x["pitch"])):
        channels, panels, pitch, cap = (row[k] for k in ("channels", "panels", "pitch", "cap"))
        shape = (channels, panels)
        if shape != prev:
            for cache in (replay, feed, packet_groups, matrix_requests):
                cache.cache_clear()
            prev = shape
        archived = row["best"]["horizontal32/stream"]
        order = archived["order"]
        params = (channels, panels, pitch, order, "horizontal32", "stream", cap, 1, 4, "shared")
        eager = replay(*params)
        assert eager == archived
        dedicated = replay(*params[:-1], "dedicated")
        updates_first = replay(*params[:-1], "updates-first")
        adaptive = {label(gate): replay(*params, gate) for gate in LTX_GATES}
        for case in (dedicated, updates_first, *adaptive.values()):
            assert case is not None
            assert all(case[k] == eager[k] for k in
                       ("rhs_loads", "issues", "result_record", "return_bytes", "inverse_adds", "inverse_copies"))
        assert all(result["gate"].get("admit", 0) + result["gate"].get("age_override", 0) <= 8
                   for result in adaptive.values())
        trials.append({**{k: row[k] for k in ("operator", "channels", "panels", "cap", "pitch")},
                       "eager": eager, "dedicated": dedicated, "update_first": updates_first, "guards": adaptive,
                       "buffered": row["best"]["horizontal32/barrier"], "direct": row["best"]["direct"],
                       "samples": row["eligibility"].get("horizontal32/stream", 0)})
    assert len(trials) == 120
    return trials, digest


def wan():
    previous, digest = wan_parent()
    by_layer = defaultdict(list)
    spec = json.loads(PROTOCOL.read_bytes())
    for layer, call in spec["pairs"]:
        blob = load(spec, f"{spec['capture']}/samples/call-{call:04d}.npz")
        by_layer[layer].extend(source_tiles(blob))
    keys = ("layer", "route", "batch", "alternate", "fanout", "result_pool", "mode")
    saved = {tuple(row[k] for k in keys): row for row in previous}
    profiles = []
    for layer, tiles in sorted(by_layer.items()):
        print(f"Wan layer {layer}", flush=True)
        for route, batch in product(("im2col", "winograd"), (1, 2, 4, 8)):
            jobs, demand = get_work(tiles, route, None, 63, 12, batch_visits(len(tiles), batch, True))
            for fanout, pool in product((1, 2), (4, 6, 10, 18)):
                baseline = (layer, route, batch, True, fanout, pool)
                base = {mode: saved[(*baseline, mode)] for mode in ("normalize-first", "updates-first", "independent")}
                if base["normalize-first"]["deadlock"]:
                    continue
                assert all(row["rhs_misses"] == demand["rhs_misses"] for row in base.values())
                for mode in ("normalize-first", "updates-first"):
                    current = live_schedule(jobs, 8, fanout, pool, mode)
                    assert all(base[mode][key] == value for key, value in current.items())
                guards = {label(gate): live_schedule(jobs, 8, fanout, pool, "guard", gate) for gate in WAN_GATES}
                assert all(not case["deadlock"] and case["peak_result_vectors"] <= pool
                           for case in guards.values())
                profiles.append(dict(zip(keys, baseline), rhs_misses=demand["rhs_misses"],
                                     eager=base["normalize-first"], update_first=base["updates-first"],
                                     independent=base["independent"], guards=guards))
    assert len(profiles) == 120
    return profiles, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    checks = dict(credit_controls() + inverse_controls())
    ltx_rows, ltx_digest = ltx()
    wan_rows, wan_digest = wan()
    result = dict(controls=checks, parents={"ltx": ltx_digest, "wan": wan_digest},
                  ltx=ltx_rows, wan=wan_rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
    print(f"Verified {checks} and {len(ltx_rows)} LTX plus {len(wan_rows)} Wan calendars.")


if __name__ == "__main__":
    main()
