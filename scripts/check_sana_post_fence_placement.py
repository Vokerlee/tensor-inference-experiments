"""Price exact QKV tile placement in result space reclaimed at the phase fence."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import PRIORITIES, Shape
from sana_native_receiver import phased_tail
from sana_ordered_consumer import CAPACITY, INPUT, REPORTS, TIMED
from sana_qkv_coupled_transfer import CoupledCalendar, PORT, RETAINED, coupled_schedule
from residual_layer_placement import ceil_div
from sana_qkv_lease_reuse import MODES
from sana_retained_qkv import PARENT, TILE, build_calendar, projection_reservation


BASELINE = REPORTS / "2026-12-20-sana-qkv-coupled-transfer/result.json.gz"
FEEDER = REPORTS / "2026-12-20-sana-qkv-feeder-banks/result.json.gz"
ROUTE = MODES["one_tile_turn_reuse"]


class ReclaimedCalendar(CoupledCalendar):
    def __init__(self, dma, result, rhs, quota, bridge, shape, width, selected, serial_fill):
        super().__init__(dma, result, rhs, quota, bridge, shape, width)
        self.tile_bytes = TILE * self.row_bytes
        _, self.result_out = projection_reservation(TILE, width, shape.panels)
        self.cache_offsets = {tile: self.result_out + i * self.tile_bytes for i, tile in enumerate(selected)}
        self.cache_end = self.result_out + len(selected) * self.tile_bytes
        assert self.cache_end <= CAPACITY and self.cache_end % PORT == 0
        self.serial_fill = serial_fill
        self.fills = {}
        self.reads = {}

    def operand_load(self, retained):
        assert retained == 0
        backing = super().operand_load(retained)

        def load(first, last, release):
            tile, offset = divmod(first, TILE)
            assert offset == 0 and last - first == TILE
            if tile not in self.cache_offsets:
                return backing(first, last, release)
            if tile not in self.fills:
                fill_ticks = self.port_ticks(self.tile_bytes, "dma", "result")
                if self.serial_fill:
                    fill_ticks = sum(ceil_div(self.tile_bytes, self.rates[port]) for port in ("dma", "result"))
                fill = self.add("dma", self.tile_bytes, "qkv_reclaimed_fill", release, ticks=fill_ticks)
                self.exclusive_accesses[fill] = ("result",)
                self.fills[tile] = fill
            fetched = self.add("move", self.tile_bytes, "qkv_reclaimed_load", release, self.fills[tile],
                               ticks=self.port_ticks(self.tile_bytes, "move", "result", "argument"))
            self.exclusive_accesses[fetched] = ("result", "argument")
            self.argument_addresses[fetched] = 0, self.tile_bytes
            self.operand_copies.append(([fetched], release, self.tile_bytes))
            self.reads[fetched] = tile
            return fetched, None

        return load

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        for tile, job in self.fills.items():
            first = self.cache_offsets[tile]
            assert self.result_out <= first <= first + self.tile_bytes <= self.cache_end
            assert finished[self.phase_task] <= started[job]
        for load, tile in self.reads.items():
            assert finished[self.fills[tile]] <= started[load]
        assert self.bytes["qkv_reclaimed_fill"] == len(self.fills) * self.tile_bytes
        assert self.bytes["qkv_reclaimed_load"] == len(self.reads) * self.tile_bytes


def run(ports, bridge, serial_fill):
    contents = {p: p.read_bytes() for p in (BASELINE, FEEDER, RETAINED, TIMED, INPUT, PARENT)}
    archive = next(c for c in json.loads(gzip.decompress(contents[BASELINE]))
                   if c["ports"] == ports and c["bridge"] == bridge)
    retained, timed, source, priced = (json.loads(contents[p]) for p in (RETAINED, TIMED, INPUT, PARENT))
    control = next(row for row in source["results"]["sana"]
                   if row["core_vectors"] == TILE and row["dma_profile"] == "rolling_lhs")
    shape = Shape(**control["shape"])
    assert shape.rows % TILE == 0
    profile = next(p for p in timed["results"] if p["ports"] == ports)
    tail = phased_tail(shape, priced["geometry"], profile)
    width = tail["panel_group"]
    old = archive["best_dma"]
    plan = next(p for p in timed["plans"] if p["order"] == old["order"])
    comparison = next(c for c in profile["comparison"] if c["order"] == old["order"])
    producer = next(p for p in retained["profiles"] if p["ports"] == ports)
    assert any((e["order"], e["quota"], e["retained"]) == (old["order"], old["quota"], 0)
               for e in producer["candidates"])

    # Use the same strongest backed prefix throughout. No selection
    # among future realizations of mask content or raw readiness.
    _, result_out = projection_reservation(TILE, width, shape.panels)
    tile_bytes = shape.panels * PORT * TILE
    slots = (CAPACITY - result_out) // tile_bytes
    total = shape.rows // TILE
    assert 0 < slots < total
    menus = {
        "backed": (),
        "first": (0,),
        "first_and_last": (0, total - 1),
        "early_range": tuple(range(slots)),
        "middle_range": tuple(range(1, slots + 1)),
        "late_range": tuple(range(total - slots, total)),
    }
    observations = []
    for mode, selected in menus.items():
        def calendar(dma, result, rhs, quota):
            return ReclaimedCalendar(dma, result, rhs, quota, bridge, shape, width, selected, serial_fill)

        cal, phase, suffix, placed, base, argument = build_calendar(
            shape, plan, comparison, profile, tail, old["quota"], False,
            calendar_type=calendar, qkv_route=ROUTE, qkv_builder=coupled_schedule,
        )
        assert placed == 0 and argument == old["argument_bytes"]
        cal.result_base = base
        cal.phase_task = phase
        cal.raw_exports = [i for i, (_, _, name, _) in enumerate(cal.tasks)
                           if name == ("row_ready" if old["order"] == "panel_backing" else "bridge_raw_store")]
        assert len(cal.raw_exports) == shape.rows
        assert tuple(sorted(cal.fills)) == selected
        for policy in PRIORITIES:
            replay = cal.simulate(policy)
            if mode == "backed":
                prior = next(r for r in archive["candidates"] if not r["retained"] and
                             (r["order"], r["quota"], r["policy"]) == (old["order"], old["quota"], policy))
                assert (replay["finish"] + suffix, replay["raw_export"], replay["tile_zero"],
                        replay["completions_sha256"]) == (
                            prior["export"], prior["raw_export"], prior["tile_zero"], prior["completions_sha256"])
            assert replay["raw_export"] <= replay["norm_fence"] <= replay["tile_zero"]
            observations.append(dict(mode=mode, tiles=selected, **replay, export=replay["finish"] + suffix,
                                     argument=argument, result=max(base, cal.cache_end),
                                     fills=dict(Counter(cal.reads.values())), fill_bytes=cal.bytes["qkv_reclaimed_fill"],
                                     reload_bytes=cal.bytes["qkv_lhs"],
                                     new_local_bytes=cal.bytes["qkv_reclaimed_load"]))
    legal = [r for r in observations if r["tile_zero"] <= old["tile_zero"] and r["raw_export"] <= old["raw_export"]]
    fastest = min(observations, key=lambda x: (x["export"], x["tile_zero"]))
    protected = min(legal, key=lambda x: (x["export"], x["tile_zero"]))
    print(ports, [(r["mode"], r["export"], r["tile_zero"], r["raw_export"]) for r in (fastest, protected)], flush=True)
    return dict(ports=ports, bridge=bridge, serial_fill=serial_fill, slots=slots,
                result_out=result_out, baseline=old, matched_retained=archive["protected"],
                fastest=fastest, protected=protected, observations=observations,
                archives={str(p.relative_to(REPORTS)): sha256(data).hexdigest() for p, data in contents.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ports", choices=("narrow", "wide"), required=True)
    parser.add_argument("--bridge", type=int, choices=(64, 256), default=256)
    parser.add_argument("--serial-fill", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.ports, args.bridge, args.serial_fill), separators=(",", ":")) + "\n")
