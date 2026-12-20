"""Price packed SANA operands when moves and matrix work share the argument port."""

import argparse
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

from check_sana_repeated_qkv_codec import EncodedBridge, get
from residual_k_service_calendar import PRIORITIES, Shape
from residual_layer_placement import ARGUMENT_CAPACITY, BANK_WORD, RHS_BLOCK, ceil_div
from sana_native_receiver import phased_tail
from sana_ordered_consumer import CAPACITY, INPUT, REPORTS, TIMED
from sana_qkv_coupled_transfer import CoupledCalendar, deadline_bound
from sana_qkv_lease_reuse import MODES
from sana_retained_qkv import PARENT, TILE, build_calendar, projection_reservation, qkv_calendar


RAW = REPORTS / "2026-12-20-sana-qkv-coupled-transfer/result.json.gz"
PACKED = REPORTS / "2026-12-20-sana-repeated-qkv-codec/result.json.gz"
MODE = "one_tile_turn_reuse"


class CodecCalendar(CoupledCalendar):
    """Reuse the addressed RHS audit and check reconstructed LHS rows individually."""

    def __init__(self, dma, result, rhs, quota, shape, width):
        super().__init__(dma, result, rhs, quota, 256, shape, width)
        self.receipts = []
        self.moves = []

    def loader(self, sizes, local, coded, stores, descriptor, grouped, decode_ticks):
        def fetch(first, last, release):
            service = lambda i: (local[i], coded[i])
            entries = tuple(range(first, last))
            if grouped:
                ordered = sorted(entries, key=service)
            else:
                ordered = entries
            endpoints = {True: [], False: []}
            tile = []
            for (here, encoded), stream in groupby(ordered, key=service):
                rows = tuple(stream)
                payload = sum(sizes[i] for i in rows)
                lane = "move" if here else "dma"
                ports = {"result", "argument"} if here else {"argument"}
                rate = min(self.rates[x] for x in {lane, *ports})
                read = ceil_div(payload, rate)
                write = ceil_div(len(rows) * self.row_bytes, self.rates["argument"])
                ticks = max(read, write, len(rows) * decode_ticks if encoded else 0)
                if encoded and decode_ticks:
                    ports.add("vector")
                name = "retained_norm_load" if here else "qkv_lhs"
                job = self.add(lane, payload, name, release, *(stores[i] for i in rows),
                               ticks=ticks + descriptor)
                self.exclusive_accesses[job] = tuple(sorted(ports))
                endpoints[here].append(job)
                tile.append((job, rows))
                self.moves.append(job)
            self.receipts.append((first, last, release, tile))

            def ready(branch):
                if len(branch) <= 1:
                    return next(iter(branch), None)
                return self.join(*branch)
            return ready(endpoints[True]), ready(endpoints[False])

        self.coded = coded
        self.local = local
        self.normalized_stores = stores
        return fetch

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        for first, last, release, tile in self.receipts:
            assert sorted(i for _, rows in tile for i in rows) == list(range(first, last))
            for job, rows in tile:
                assert finished[release] <= started[job]
                for i in rows:
                    lhs = (i - first) * self.row_bytes
                    assert lhs % 256 == 0 and lhs + self.row_bytes <= self.lhs_stop
                    assert finished[self.normalized_stores[i]] <= started[job]
                    if self.local[i]:
                        stop = self.result_base + (self.local_slot[i] + 1) * self.stored_bytes
                        assert stop <= self.result_reserved <= CAPACITY


def model(shape, plan, comparison, profile, tail, quota, packed, period, limit, descriptor, grouped, codec_ticks,
          *, before_dispatch=None):
    width = tail["panel_group"]
    rates = (profile[k] for k in ("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick"))
    raw = shape.panels * BANK_WORD
    stored = packed or raw
    argument, downstream = projection_reservation(TILE, width, shape.panels)
    scratch = 2 * raw if packed else 0
    base = max(downstream, plan["result_bytes"] + quota * raw) + scratch
    capacity = (CAPACITY - base) // stored
    active = [not period or (i + 1) % period != 0 for i in range(shape.rows)]
    if limit is None:
        limit = min(shape.rows, capacity)
    local = [i < limit and fits for i, fits in enumerate(active)]
    coded = [bool(packed) and fits for fits in active]
    sizes = [stored if enabled else raw for enabled in coded]
    slots = limit if packed else sum(local)
    assert base + slots * stored <= CAPACITY and argument <= ARGUMENT_CAPACITY
    cal = CodecCalendar(*rates, quota, shape, width)
    bridge = EncodedBridge(shape, plan, cal, sizes, local, codec_ticks, coded)
    bridge.build()
    phase = cal.join(*range(len(cal.tasks)))
    cal.phase_task = phase
    cal.result_base = base
    cal.result_reserved = base + slots * stored
    cal.stored_bytes = stored
    cal.local_slot = {i: j if not packed else i for j, i in
                      enumerate(i for i, kept in enumerate(local) if kept)}
    cal.raw_exports = bridge.exports
    qkv_calendar(cal, shape, slots, phase, TILE, width, **MODES[MODE],
                 input_loader=cal.loader(sizes, local, coded, bridge.prepared, descriptor, grouped, codec_ticks))
    assert cal.bytes["retained_norm_store"] == sum(n for n, flag in zip(sizes, local, strict=True) if flag)
    assert cal.bytes["bridge_norm_store"] == sum(n for n, flag in zip(sizes, local, strict=True) if not flag)
    assert cal.bytes["qkv_rhs"] == 3 * shape.panels**2 * RHS_BLOCK
    assert cal.bytes["qkv_issue"] == shape.rows * 3 * shape.panels**2 * BANK_WORD
    for name, amount in comparison["bytes"].items():
        assert cal.bytes[name] == amount, name
    suffix = tail["phases"]["qk_dma"] + tail["phases"]["qk_vector"]
    bounds = {"first": deadline_bound(cal, phase, cal.qkv_tile_writes[0]), "final": deadline_bound(cal, phase)}
    screen = before_dispatch(cal, suffix) if before_dispatch else None
    schedules = [cal.simulate(p) for p in PRIORITIES]
    for schedule in schedules:
        schedule["export"] = schedule["finish"] + suffix
        assert bounds["first"]["bound"] <= schedule["tile_zero"]
        assert bounds["final"]["bound"] + suffix <= schedule["export"]
    return dict(order=plan["order"], quota=quota, period=period, packed=packed,
                descriptor=descriptor, grouped=grouped, codec_ticks=codec_ticks,
                retained=sum(local), result_bytes=cal.result_reserved, limits=bounds,
                bytes=dict(cal.bytes), moves=len(cal.moves), schedules=schedules,
                **({"screen": screen} if screen is not None else {}))


def raw_replay(shape, plan, comparison, profile, tail, expected):
    def make(dma, result, rhs, quota):
        return CoupledCalendar(dma, result, rhs, quota, 256, shape, tail["panel_group"])

    def schedule(cal, shape, retained, phase, tile, width, **route):
        return qkv_calendar(cal, shape, retained, phase, tile, width, **route,
                            input_loader=cal.operand_load(retained))

    cal, phase, suffix, retained, base, _ = build_calendar(
        shape, plan, comparison, profile, tail, expected["quota"], bool(expected["retained"]),
        calendar_type=make, qkv_route=MODES[MODE], qkv_builder=schedule)
    cal.phase_task = phase
    cal.result_base = base
    label = "row_ready" if plan["order"] == "panel_backing" else "bridge_raw_store"
    cal.raw_exports = [i for i, (_, _, name, _) in enumerate(cal.tasks) if name == label]
    actual = cal.simulate(expected["policy"])
    assert retained == expected["retained"]
    assert actual["completions_sha256"] == expected["completions_sha256"]
    assert actual["tile_zero"] == expected["tile_zero"] and actual["finish"] + suffix == expected["export"]


def run(ports, *, before_dispatch=None):
    native, timed, source = (get(p) for p in (PARENT, TIMED, INPUT))
    profile = next(p for p in timed["results"] if p["ports"] == ports)
    shape = Shape(**next(row["shape"] for row in source["results"]["sana"]
                         if row["core_vectors"] == TILE and row["dma_profile"] == "rolling_lhs"))
    tail = phased_tail(shape, native["geometry"], profile)
    priced = {r["order"]: r for r in profile["comparison"]}
    plans = {p["order"]: p for p in timed["plans"]}
    raw = next(x for x in get(RAW) if x["ports"] == ports and x["bridge"] == 256)
    codec = get(PACKED)[ports]
    order = codec["reference"]["order"]
    period = 0 if ports == "narrow" else 2
    picked = min((r for r in codec["rows"] if r["order"] == order and r["cost"] == "stream"
                  and r["fallback_period"] == period and r["placement"] == "all" and r["retained"]
                  and (not period or r["static"])),
                 key=lambda row: min(s["export"] for s in row["schedules"]))
    quota = picked["quota"]
    expected = min((r for r in raw["candidates"] if r["order"] == order and r["quota"] == quota),
                   key=lambda r: r["export"])
    backed = raw["best_dma"]
    eligible = [r for r in raw["candidates"] if r["tile_zero"] <= backed["tile_zero"]
                and r["raw_export"] <= backed["raw_export"]]
    strongest = min(eligible, key=lambda x: x["export"])
    settings = []
    for slots in sorted({quota, backed["quota"], strongest["quota"]}):
        matched = min((r for r in raw["candidates"] if r["order"] == order and r["quota"] == slots),
                      key=lambda r: r["export"])
        raw_replay(shape, plans[order], priced[order], profile, tail, matched)
        for descriptor, grouped in ((0, True), (1, False)):
            for ticks in (0, shape.panels):
                row = model(shape, plans[order], priced[order], profile, tail, slots, codec["size"],
                            period, None, descriptor, grouped, ticks, before_dispatch=before_dispatch)
                settings.append(row)
            retained = next(r["retained"] for r in settings if r["quota"] == slots and r["descriptor"] == descriptor and r["codec_ticks"])
            raw_bytes = shape.panels * BANK_WORD
            argument, downstream = projection_reservation(TILE, tail["panel_group"], shape.panels)
            cap = (CAPACITY - max(downstream, plans[order]["result_bytes"] + slots * raw_bytes)) // raw_bytes
            if period == 0:
                limit = min(retained, cap)
            else:
                assert period == 2 and retained <= cap
                limit = min(shape.rows, 2 * retained - 1)
            for mask, size in ((period, limit), (0, 0), (0, min(cap, shape.rows))):
                settings.append(model(shape, plans[order], priced[order], profile, tail, slots, 0,
                                      mask, size, descriptor, grouped, 0))
    return dict(ports=ports, reference=strongest, backed=backed, reproduced=expected,
                settings=settings, hashes={p.parent.name: sha256(p.read_bytes()).hexdigest()
                                           for p in (PARENT, TIMED, INPUT, RAW, PACKED)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ports", choices=("narrow", "wide"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.ports), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
