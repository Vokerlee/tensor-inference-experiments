"""Price a finite pointwise feeder against exact SANA QKV storage."""

import argparse
from hashlib import sha256
import gzip
import json
from pathlib import Path

from residual_k_service_calendar import PRIORITIES, Shape
from residual_layer_placement import ARGUMENT_CAPACITY, BANK_WORD, RHS_BLOCK, groups
from sana_native_receiver import phased_tail
from sana_ordered_consumer import CAPACITY, ConsumerCalendar, INPUT, REPORTS, TIMED
from sana_qkv_lease_reuse import MODES
from sana_qkv_stat_rematerialization import NATIVE, STATS_BYTES, StatBridge, candidate
from sana_retained_qkv import TILE, projection_reservation, qkv_calendar


REMAT = REPORTS / "2026-12-20-sana-qkv-stat-rematerialization/result.json"
LEASE = REPORTS / "2026-12-20-sana-qkv-lease-reuse/result.json.gz"
EXCHANGE = REPORTS / "2026-12-20-sana-qkv-boundary-exchange/result.json.gz"
CHUNK = 4
SLOTS = 2
PIPELINE = 4
RATES = (64, 128, 256)
CAPS = (631808, CAPACITY)


def div_up(amount, width):
    return (amount + width - 1) // width


class FeederCalendar(ConsumerCalendar):
    def __init__(self, profile, quota, lanes, offload):
        super().__init__(*(profile[k] for k in ("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick")), quota)
        self.rates.update(argument=256, feeder=lanes)
        self.offload = offload
        self.qkv_tile_writes = {}
        self.exports = []
        self.pending = []

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        if self.offload and kind in ("qkv_cast", "rounded_join"):
            lanes = amount // (4 if kind == "rounded_join" else 2)
            return self.pointwise("feeder_" + kind, lanes, *dependencies, amount=amount, stages=2 if kind == "rounded_join" else 1)
        return super().add(resource, amount, kind, *dependencies, ticks=ticks)

    def pointwise(self, kind, lanes, *dependencies, amount=0, stages=PIPELINE):
        return self.add("feeder", amount, kind, *dependencies, ticks=div_up(lanes, self.rates["feeder"]) + stages - 1)

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        self.raw_export = max(finished[i] for i in self.exports)
        self.tile_zero = max(finished[i] for i in self.qkv_tile_writes[0])
        events = sorted((t, delta) for acquire, release in self.pending
                        for t, delta in ((started[acquire], 1), (finished[release], -1)))
        live = 0
        for _, change in events:
            live += change
            assert 0 <= live <= SLOTS
        assert live == 0


class FeederBridge(StatBridge):
    def __init__(self, shape, plan, cal, retained, rematerialize):
        super().__init__(shape, plan, cal, retained, rematerialize)
        self.rematerialize = rematerialize

    def normalize(self, ready):
        if self.rematerialize and len(self.prepared) >= self.retained:
            return super().normalize(ready)
        if self.cal.offload:
            stats = self.cal.add("vector", 0, "layernorm_stats", ready, ticks=self.stat_ticks)
            norm = self.cal.pointwise("feeder_normalize", self.shape.n, stats)
        else:
            norm = self.cal.add("vector", 0, "layernorm_and_modulation", ready, ticks=self.norm_ticks)
        if len(self.prepared) < self.retained:
            return self.cal.add("result", self.row_bytes, "retained_norm_store", norm)
        return self.cal.add("dma", self.row_bytes, "bridge_norm_store", norm)


def input_chunks(cal, shape, retained, rematerialize, shared_rebuild):
    slot_free = [None] * SLOTS
    row_bytes = shape.panels * BANK_WORD
    counts = []

    def load(first, last, argument_release):
        delivered = []
        for i, (start, stop) in enumerate(groups(last - first, CHUNK)):
            left, right = first + start, first + stop
            rows = right - left
            local_rows = max(0, min(right, retained) - left)
            external = rows - local_rows
            slot = i % SLOTS
            free = (argument_release, slot_free[slot])
            raw = norm = local = None
            if local_rows:
                local = cal.add("result", local_rows * row_bytes, "retained_norm_load", *free)
            if external:
                if rematerialize:
                    raw = cal.add("dma", external * row_bytes, "raw_skip_reload_for_qkv", *free)
                    state = cal.add("result", external * STATS_BYTES, "normalization_state_load", *free)
                    if shared_rebuild:
                        duration = div_up(external * shape.n, cal.rates["feeder"]) + PIPELINE - 1
                        norm = cal.add("vector", 0, "shared_rematerialize", raw, state, ticks=duration)
                    else:
                        norm = cal.pointwise("feeder_rematerialize", external * shape.n, raw, state)
                else:
                    norm = cal.add("dma", external * row_bytes, "qkv_lhs", *free)
            written = cal.add("argument", rows * row_bytes, "qkv_feeder_write", local, norm)
            cal.pending.append((cal.join(*free), written))
            slot_free[slot] = written
            delivered.append(written)
            counts.append((local_rows, external))
        return None, cal.join(*delivered)

    return load, counts


def audit(cal, shape, comparison, counts, retained, rematerialize):
    for key, value in comparison["bytes"].items():
        if key == "rounded_join":
            assert cal.bytes[key] + cal.bytes["feeder_rounded_join"] == value
        else:
            assert cal.bytes[key] == value
    row_bytes = shape.panels * BANK_WORD
    local = sum(a for a, _ in counts)
    external = sum(b for _, b in counts)
    assert cal.bytes["bridge_raw_store"] == (0 if comparison["order"] == "panel_backing" else shape.output)
    assert cal.bytes["retained_norm_load"] == local * row_bytes
    assert cal.bytes["qkv_feeder_write"] == (local + external) * row_bytes
    assert cal.bytes["normalization_state_store"] == ((shape.rows - retained) * STATS_BYTES if rematerialize else 0)
    assert cal.bytes["normalization_state_load"] == (external * STATS_BYTES if rematerialize else 0)
    assert cal.bytes["raw_skip_reload_for_qkv" if rematerialize else "qkv_lhs"] == external * row_bytes
    assert cal.bytes["qkv_rhs"] == 3 * shape.panels**2 * RHS_BLOCK
    assert cal.bytes["qkv_issue"] == shape.rows * 3 * shape.panels**2 * BANK_WORD
    assert cal.bytes["qkv_store"] == 3 * shape.output


def build_feeder(shape, plan, comparison, profile, tail, quota, kept, cap, lanes, rematerialize, offload,
                 *, restore_writes=False, shared_rebuild=False, calendar_type=FeederCalendar,
                 loader_type=input_chunks):
    cal = calendar_type(profile, quota, lanes, offload)
    row_bytes = shape.panels * BANK_WORD
    scratch = SLOTS * CHUNK * (row_bytes + STATS_BYTES)
    width = tail["panel_group"]
    argument, downstream = projection_reservation(TILE, width, shape.panels)
    assert argument + scratch <= ARGUMENT_CAPACITY
    base = max(plan["result_bytes"] + quota * row_bytes, downstream)
    fields = STATS_BYTES if rematerialize else 0
    if base + shape.rows * fields > cap:
        return None
    retained = min(shape.rows, (cap - base - shape.rows * fields) // (row_bytes - fields)) if kept else 0
    bridge = FeederBridge(shape, plan, cal, retained, rematerialize)
    bridge.build()
    cal.exports = bridge.exports
    if restore_writes:
        for state in bridge.prepared[retained:]:
            cal.add("dma", row_bytes, "restored_normalized_write", state)
        assert cal.bytes["restored_normalized_write"] == (shape.rows - retained) * row_bytes
    upstream = cal.join(*range(len(cal.tasks)))
    loader, counts = loader_type(cal, shape, retained, rematerialize, shared_rebuild)
    qkv_calendar(cal, shape, retained, upstream, TILE, width, input_loader=loader,
                 **MODES["one_tile_turn_reuse"])
    audit(cal, shape, comparison, counts, retained, rematerialize)
    tail_ticks = tail["phases"]["qk_dma"] + tail["phases"]["qk_vector"]
    record = dict(order=plan["order"], quota=quota, kept=kept, retained=retained, rematerialize=rematerialize,
                  offload=offload, result_bytes=base + retained * row_bytes + (shape.rows - retained) * fields,
                  argument_bytes=argument + scratch, bytes=dict(cal.bytes))
    return cal, tail_ticks, record


def measure(*args, **kwargs):
    built = build_feeder(*args, **kwargs)
    if built is None:
        return None
    cal, tail_ticks, record = built
    cases = []
    for policy in PRIORITIES:
        row = cal.simulate(policy)
        cases.append(dict(**row, export=row["finish"] + tail_ticks, raw_export=cal.raw_export, tile_zero=cal.tile_zero))
    return dict(**record, schedules=cases)


def select_prior(payload, ports):
    return next(row for row in payload["results"] if row["ports"] == ports)


def archive_plans(lease, exchange, cap):
    rows = [dict(order=r["order"], quota=r["quota"], retained=r["retained"],
                 result_bytes=r["result_bytes"], mode=r["mode"], **cal)
            for r in lease["records"] if r["result_bytes"] <= cap for cal in r["calendars"]]
    rows.extend(dict(order=r["order"], quota=r["quota"], retained=r["retained"],
                     result_bytes=r["result_peak"], mode="exchange", **cal)
                for r in exchange["options"] if r["result_peak"] <= cap for cal in r["calendars"])
    return rows


def score(row):
    return row["export"], row["tile_zero"], row.get("raw_export", 0)


def evaluate(ports, lanes, ablation=False):
    evidence = {p: p.read_bytes() for p in (REMAT, LEASE, EXCHANGE, NATIVE, TIMED, INPUT)}
    remat, native, timed, source = (json.loads(evidence[p]) for p in (REMAT, NATIVE, TIMED, INPUT))
    lease, exchange = (select_prior(json.loads(gzip.decompress(evidence[p])), ports) for p in (LEASE, EXCHANGE))
    shape = Shape(**next(r["shape"] for r in source["results"]["sana"]
                         if r["core_vectors"] == 128 and r["dma_profile"] == "rolling_lhs"))
    profile = next(r for r in timed["results"] if r["ports"] == ports)
    context = next(r for r in remat["profiles"] if r["ports"] == ports)
    matches = {r["order"]: r for r in profile["comparison"]}
    plans = {r["order"]: r for r in timed["plans"]}
    tail = phased_tail(shape, native["geometry"], profile)
    for route in ("fused", "free_epilogue"):
        previous = context["best"][route]
        r = candidate(shape, plans[previous["order"]], matches[previous["order"]], profile, tail,
                      previous["quota"], route, bool(previous["retained"]))
        assert r == previous

    results = []
    for cap in CAPS:
        prior = archive_plans(lease, exchange, cap)
        assert prior
        best_archived = min(prior, key=score)
        root_keys = {(best_archived["order"], best_archived["quota"])}
        for route in ("fused", "free_epilogue"):
            old = [r for r in context["candidates"] if r["route"] == route and r["result_bytes"] <= cap]
            if old:
                best = min(old, key=lambda row: row["ticks"])
                root_keys.add((best["order"], best["quota"]))
        trials = []
        for order, quota in sorted(root_keys):
            for kept in (False, True):
                for rebuilt, offload in ((False, False), (False, True), (True, False), (True, True)):
                    row = measure(shape, plans[order], matches[order], profile, tail, quota, kept, cap, lanes,
                                  rebuilt, offload)
                    if row is not None:
                        trials.append(row)
        flattened = [dict(**{k: v for k, v in row.items() if k != "schedules"}, **item)
                     for row in trials for item in row["schedules"]]
        matching = [r for r in flattened if not r["rematerialize"]]
        best_static = min(matching, key=score)
        rebuilt = [r for r in flattened if r["rematerialize"]]
        best_remat = min(rebuilt, key=score, default=None)
        guard = [r for r in rebuilt if r["raw_export"] <= best_static["raw_export"]
                 and r["tile_zero"] <= min(best_static["tile_zero"], best_archived["tile_zero"])]
        best_protected = min(guard, key=score, default=None)
        print(ports, lanes, cap, "archived", score(best_archived), "static", score(best_static),
              "remat", score(best_remat) if best_remat else None,
              "protected", score(best_protected) if best_protected else None, flush=True)
        row = dict(cap=cap, layouts=sorted(root_keys), prior=best_archived, static=best_static,
                   remat=best_remat, protected=best_protected, trials=trials)
        if ablation and best_remat:
            chosen = best_protected or best_remat
            order = chosen["order"]
            row["ablation"] = {}
            alternatives = (
                ("restore_writes", chosen["offload"], {"restore_writes": True}),
                ("shared_rebuild", chosen["offload"], {"shared_rebuild": True}),
                ("routing_only", False, {"shared_rebuild": True}),
            )
            for label, offload, kwargs in alternatives:
                alternative = measure(shape, plans[order], matches[order], profile, tail,
                                      chosen["quota"], chosen["kept"], cap, lanes, True,
                                      offload, **kwargs)
                same_priority = next(r for r in alternative["schedules"] if r["policy"] == chosen["policy"])
                row["ablation"][label] = dict(chosen=score(chosen), same_priority=same_priority,
                                               best=min(alternative["schedules"], key=score),
                                               bytes=alternative["bytes"])
        results.append(row)
    return dict(ports=ports, lanes=lanes, inputs={p.parent.name: sha256(v).hexdigest() for p, v in evidence.items()},
                results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ports", choices=("narrow", "wide"), required=True)
    parser.add_argument("--lanes", type=int, choices=RATES, required=True)
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.ports, args.lanes, args.ablation), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
