"""Separate slot affinity, retirement boundary, and receiver service."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from itertools import combinations_with_replacement, product
import json
from pathlib import Path

from audit_learned_wan_rhs_scales import PROTOCOL, load, source_tiles
from audit_ltx_streamed_inverse_service import BASE, frozen, replay
from audit_wan_panel_batching import batch_visits, live_schedule
from audit_wan_partial_service import Job, get_work
from ltx_banked_lowering_schedule import feed, matrix_requests, packet_groups


PARENT = BASE / "2026-12-18-receiver-service-admission"
SLOTS = (15, 3, 12, 1, 2, 4, 8)
CHILDREN = ((1, 2), (3, 4), (5, 6), (), (), (), ())
WAN_POLICIES = ("normalize-first", "updates-first", "independent", "guard")
LTX_POLICIES = ("shared", "updates-first", "dedicated")


def subtree_demand(counts):
    remaining = [0] * len(SLOTS)
    for node in range(len(SLOTS) - 1, -1, -1):
        remaining[node] = counts[node] + sum(remaining[child] for child in CHILDREN[node])
    return remaining


@lru_cache(maxsize=16384)
def literal_match(requests, free):
    if not requests:
        return True
    first, *rest = requests
    candidates = SLOTS[first] & free
    while candidates:
        selected = candidates & -candidates
        candidates ^= selected
        if literal_match(tuple(rest), free ^ selected):
            return True
    return False


def allocator_controls():
    checks = Counter()
    for size, free in product(range(6), range(16)):
        for requests in combinations_with_replacement(range(len(SLOTS)), size):
            need = tuple(requests.count(node) for node in range(len(SLOTS)))
            matched = literal_match(requests, free)
            assert matched == all(demand <= (free & mask).bit_count()
                                  for demand, mask in zip(subtree_demand(need), SLOTS, strict=True))
            if free.bit_count() >= size and not matched:
                checks["aggregate_false_admits"] += 1
            checks["laminar_controls"] += 1
    # One early request can use either slot; a late request can specify
    # either single slot. Every realized pair is matchable in hindsight.
    # Every first placement fails one late alternative without migration.
    for future in (3, 4):
        assert literal_match((1, future), 3)
    for first_placement in (1, 2):
        assert not all(literal_match((future,), 3 ^ first_placement) for future in (3, 4))
        checks["irrevocable_placements"] += 1
    assert checks["aggregate_false_admits"] > 0
    return dict(checks)


def placement_controls():
    checks = Counter()
    futures = tuple(r for size in range(3) for r in combinations_with_replacement(range(len(SLOTS)), size))
    envelopes = {r: subtree_demand(tuple(r.count(node) for node in range(len(SLOTS)))) for r in futures}
    for free in range(16):
        reachable = [future for future in futures if literal_match(future, free)]
        for a, b in combinations_with_replacement(reachable, 2):
            envelope = [max(x, y) for x, y in zip(envelopes[a], envelopes[b], strict=True)]
            reachable_slots = free
            for mask, demand in zip(SLOTS, envelope, strict=True):
                if (free & mask).bit_count() == demand:
                    reachable_slots &= ~mask
            for required, compatibility in enumerate(SLOTS):
                expected = 0
                for position in range(4):
                    bit = 1 << position
                    if bit & free & compatibility and literal_match(a, free ^ bit) and literal_match(b, free ^ bit):
                        expected |= bit
                assert expected == reachable_slots & compatibility
                checks["first_placement_controls"] += 1
                if not expected and literal_match((required, *a), free) and literal_match((required, *b), free):
                    checks["clairvoyant_only"] += 1
    assert checks["clairvoyant_only"] > 0
    return dict(checks)


def exclusive_release_control():
    jobs = tuple(Job(0, True, 0, ((tile, panel, 0),))
                 for tile, panel in product(range(2), range(2)))
    rows = {}
    for mode in ("independent", "normalize-first"):
        early = live_schedule(jobs, 1, 1, 2, mode)
        late = live_schedule(jobs, 1, 1, 2, mode, norm_release="completion")
        rows[mode] = [early["finish"], late["finish"]]
    assert rows["independent"][0] < rows["independent"][1]
    assert rows["normalize-first"][0] == rows["normalize-first"][1]
    return rows


def ltx(previous):
    trials = []
    prev = None
    rows = sorted(previous, key=lambda x: (x["channels"], x["panels"], x["operator"], x["cap"], x["pitch"]))
    for row in rows:
        shape = (row["channels"], row["panels"])
        if shape != prev:
            for cache in (replay, feed, packet_groups, matrix_requests):
                cache.cache_clear()
            prev = shape
        order = row["eager"]["order"]
        params = (*shape, row["pitch"], order, "horizontal32", "stream", row["cap"], 1, 4)
        scenarios = {}
        for policy, name in zip(LTX_POLICIES, ("eager", "update_first", "dedicated"), strict=True):
            reference = replay(*params, policy)
            assert reference == row[name]
            pooled = replay(*params, policy, handoff="pooled")
            priced = replay(*params, policy, handoff="pooled", handoff_ticks=1)
            for key in ("issues", "rhs_loads", "rhs_slots", "inverse_adds", "inverse_copies", "return_bytes", "result_record"):
                assert pooled[key] == priced[key] == reference[key]
            assert pooled["result_peak"] <= row["cap"] and priced["result_peak"] <= row["cap"]
            scenarios[policy] = {"named": reference, "pooled": pooled, "pooled-priced": priced}
        trials.append({**{k: row[k] for k in ("operator", "channels", "panels", "cap", "pitch")},
                       "scenarios": scenarios})
    assert len(trials) == 120
    return trials


def wan(previous):
    by_layer = defaultdict(list)
    spec = json.loads(PROTOCOL.read_bytes())
    for layer, call in spec["pairs"]:
        blob = load(spec, f"{spec['capture']}/samples/call-{call:04d}.npz")
        by_layer[layer].extend(source_tiles(blob))
    cases = []
    visits = None
    sharing = ("normalize-first", "updates-first", "guard")
    invariant = ("finish", "matrix_stall", "peak_partial_vectors", "vector_update_service",
                 "normalization_service", "shared_work_floor", "blocked_update_events")
    for row in previous:
        layer, route, batch, _, fanout, pool = (row[k] for k in
                                                ("layer", "route", "batch", "alternate", "fanout", "result_pool"))
        visit_key = (layer, route, batch)
        if visit_key != visits:
            tiles = by_layer[layer]
            jobs, demand = get_work(tiles, route, None, 63, 12, batch_visits(len(tiles), batch, True))
            visits = visit_key
        assert demand["rhs_misses"] == row["rhs_misses"]
        references = (row["eager"], row["update_first"], row["independent"], row["guards"]["4/16/0"])
        scenarios = {}
        for policy, saved in zip(WAN_POLICIES, references, strict=True):
            gate = (4, 16, 0) if policy == "guard" else None
            dispatch = live_schedule(jobs, 8, fanout, pool, policy, gate)
            assert all(saved[k] == value for k, value in dispatch.items())
            complete = live_schedule(jobs, 8, fanout, pool, policy, gate, norm_release="completion")
            if policy in sharing:
                assert not complete["deadlock"]
                assert all(complete[k] == dispatch[k] for k in invariant)
                if gate is not None:
                    assert complete["gate"] == dispatch["gate"]
            scenarios[policy] = {"dispatch": dispatch, "completion": complete}
        cases.append(dict(layer=layer, route=route, batch=batch, fanout=fanout,
                          pool=pool, scenarios=scenarios))
    assert len(cases) == 120
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    controls = {**allocator_controls(), **placement_controls()}
    previous, digest = frozen(PARENT, "report.json.gz")
    ltx_rows = ltx(previous["ltx"])
    wan_rows = wan(previous["wan"])
    record = dict(controls=controls, release_control=exclusive_release_control(), parent=digest, ltx=ltx_rows, wan=wan_rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(json.dumps(record, allow_nan=False).encode(), mtime=0))
    print(f"Verified {controls} and {len(ltx_rows)} LTX plus {len(wan_rows)} Wan ownership calendars.")


if __name__ == "__main__":
    main()
