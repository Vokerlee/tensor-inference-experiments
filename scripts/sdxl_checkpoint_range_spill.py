"""Price an exact split second checkpoint beside an untouched SDXL neighbor."""

import argparse
from dataclasses import dataclass
import gzip
import json
from pathlib import Path

from residual_k_service_calendar import PRIORITIES
from sdxl_neighbor_range_migration import FragmentCredit, MigrationCalendar
from sdxl_partial_result_release import BATCH, HALF, RangeCalendar, RangeCredit
from sdxl_prefix_queue_observation import ARCHIVE, DEPENDENCY, SOURCE_CHANNELS, run, signature
from sdxl_shortcut_layer_calendar import PARTIAL_WORD, RESULT_CAPACITY, ROOT, TILE


RANGES = ROOT / "reports/statistics/2026-12-20-range-ownership-handoff/sdxl.json.gz"
MIGRATION = ROOT / "reports/statistics/2026-12-20-sdxl-neighbor-range-migration/result.json.gz"
DMA = 128
ROWS = HALF // PARTIAL_WORD


class OutputCalendar(RangeCalendar):
    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        stores = [i for i, task in enumerate(self.tasks) if task[2] == "neighbor_vector_store"]
        half = TILE // (2 * BATCH)
        assert len(stores) == 2 * half
        self.markers["ready_half_store"] = finished[stores[(self.ready_position + 1) * half - 1]]


@dataclass(frozen=True)
class OutputCredit(RangeCredit):
    calendar = OutputCalendar

    def release(self, cal):
        cal.ready_position = int(self.first != self.ready_at.index(0))
        return super().release(cal)


class SpillCalendar(OutputCalendar):
    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        order = ("split_checkpoint_read", "split_checkpoint_spill",
                 "split_checkpoint_reload", "split_checkpoint_restore")
        events = [[(started[i], finished[i]) for i, task in enumerate(self.tasks) if task[2] == name]
                  for name in order]
        if not events[0]:
            return
        for read, write, load, restore in zip(*events, strict=True):
            assert read[1] <= write[0] and write[1] <= load[0] and load[1] <= restore[0]
        assert len(events[0]) == 2 and events[1][0][1] <= events[0][1][0]
        self.markers["split_io"] = dict(zip(order, events, strict=True))
        self.markers["split_backing_bytes"] = sum(self.bytes[name] for name in order[1:3])


@dataclass(frozen=True)
class SpillCredit(OutputCredit):
    calendar = SpillCalendar


class ReservedPorts:
    def __init__(self, dma, result, rhs):
        super().__init__(dma, result, rhs)
        self.ready_half_fences = {}

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        fence = self.ready_half_fences.get(resource) if (amount if ticks is None else ticks) else None
        return super().add(resource, amount, kind, *dependencies, fence, ticks=ticks)


def fence_ready_half(cal, finish):
    cal.ready_half_fences = {resource: i for i, (resource, ticks, _, _) in
                             enumerate(cal.tasks[:finish + 1]) if ticks}


class ReservedCalendar(ReservedPorts, SpillCalendar):
    pass


class ReservedMigrationCalendar(ReservedPorts, MigrationCalendar):
    pass


@dataclass(frozen=True)
class ReservedMigrationCredit(FragmentCredit):
    calendar = ReservedMigrationCalendar

    def release(self, cal):
        assert self.protect_first
        release = super().release(cal)
        fence_ready_half(cal, cal.neighbor["neighbor_half_1"][1])
        return release


@dataclass(frozen=True)
class ReservedCredit(SpillCredit):
    calendar = ReservedCalendar

    def release(self, cal):
        assert self.first == self.ready_at.index(0)
        release = super().release(cal)
        stores = [i for i, task in enumerate(cal.tasks) if task[2] == "neighbor_vector_store"]
        fence_ready_half(cal, stores[TILE // (2 * BATCH) - 1])
        return release


def summarize(row, mode, ready):
    events = row["events"]
    ready_half = events.get("ready_half_store")
    if ready_half is None:
        ready_half = events[f"neighbor_half_{ready}"][1]
    backing = 2 * sum(row["spilled"]) * TILE * PARTIAL_WORD
    if mode.startswith("migrate"):
        backing += 2 * HALF
    backing += events.get("split_backing_bytes", 0)
    return dict(mode=mode, template=signature(row), policy=row["policy"], early=ready_half,
                finish=row["finish"], backing=backing, parked=row["parked"],
                result_peak=row["result_peak"], argument_peak=row["argument_peak"], staged=events.get("split_io"))


def evaluate(tails, *, reserve=False):
    archive = json.loads(ARCHIVE.read_bytes())["results"]
    profile = next(row for row in archive if (row["dma"], row["tails"]) == (DMA, tails))
    archives = json.loads(gzip.decompress(RANGES.read_bytes()))[f"{DMA}-{tails}"]["data"]
    parents = json.loads(gzip.decompress(MIGRATION.read_bytes()))
    cut = next(c for c in json.loads(DEPENDENCY.read_bytes())["cases"] if c["k"] == SOURCE_CHANNELS)
    contract = next(c for c in cut["contracts"] if c["order"] == "channel_first")
    menu = sorted({signature(x) for x in profile["calendars"]})
    parent = next(row for row in parents["results"] if (row["dma"], row["tails"]) == (DMA, tails))
    comparison = []
    for label in (("conflict_last",) if reserve else ("conflict_first", "conflict_last")):
        fixture = tuple(archives["cases"][label]["readies"])
        ready = fixture.index(0)
        old = next(row for row in parent["records"] if row["fixture"] == label)
        regular, candidates = [], []
        seen = {}
        for template in menu:
            pair = template[2] == (False, False)
            for first in (0, 1):
                for priority in PRIORITIES:
                    for partial in ((False, True) if pair else (False,)):
                        candidate = run(contract, DMA, tails, template, priorities=(priority,),
                                        credit=OutputCredit(fixture, first, partial))
                        if candidate:
                            row = summarize(candidate, "range" if partial else "whole", ready)
                            regular.append(row)
                            seen["regular", template, first, priority, partial] = row
                    if pair:
                        result = run(contract, DMA, tails, template, priorities=(priority,),
                                     credit=SpillCredit(fixture, first, False), checkpoint_tail_rows=ROWS)
                        assert result is not None
                        summary = summarize(result, "split", ready)
                        assert summary["backing"] == 2 * HALF
                        assert summary["result_peak"] + 2 * HALF == RESULT_CAPACITY
                        candidates.append(summary)
        best = min(regular, key=lambda row: row["finish"])
        assert best["finish"] == old["original_best"]["finish"]
        cutoff = min(row["early"] for row in regular)
        if reserve:
            gated = []
            for template in menu:
                pair = template[2] == (False, False)
                for priority in PRIORITIES:
                    for partial in ((False, True) if pair else (False,)):
                        if ("regular", template, ready, priority, partial) not in seen:
                            continue
                        control = run(contract, DMA, tails, template, priorities=(priority,),
                                      credit=ReservedCredit(fixture, ready, partial))
                        row = summarize(control, "reserved_range" if partial else "reserved_whole", ready)
                        regular.append(row)
                    if pair:
                        candidate = run(contract, DMA, tails, template, priorities=(priority,),
                                        credit=ReservedCredit(fixture, ready, False), checkpoint_tail_rows=ROWS)
                        assert candidate is not None
                        row = summarize(candidate, "reserved_split", ready)
                        assert row["backing"] == 2 * HALF
                        assert row["result_peak"] + 2 * HALF == RESULT_CAPACITY
                        gated.append(row)
            candidates += gated
        migrated = [summarize(row, "migrate", ready) for row in old["migrations"]]
        if old["protected"]:
            migrated.append(summarize(old["protected"], "migrate_early_first", ready))
        if reserve:
            for template in (layout for layout in menu if layout[2] == (False, False)):
                for priority in PRIORITIES:
                    for separate in (False, True):
                        candidate = run(contract, DMA, tails, template, priorities=(priority,),
                                        credit=ReservedMigrationCredit(fixture, ready, separate, protect_first=True))
                        if candidate is not None:
                            migrated.append(summarize(candidate, "migrate_reserved", ready))
        control = regular + migrated
        key = lambda row: (row["finish"], row["early"], row["backing"])
        feasible = [row for row in control if row["early"] <= cutoff]
        allowed = [row for row in candidates if row["early"] <= cutoff]
        row = dict(fixture=label, deadline=cutoff, best_control=min(control, key=key),
                   protected_control=min(feasible, key=key), best_split=min(candidates, key=key),
                   protected_split=min(allowed, key=key, default=None), tried=len(candidates))
        if old["ready_first"]:
            original = old["ready_first"]["events"]["first_neighbor_half_store"]
            row["archive_deadline"] = original
            row["archive_control"] = min((x for x in control if x["early"] <= original), key=key)
            row["archive_split"] = min((x for x in candidates if x["early"] <= original), key=key, default=None)
        comparison.append(row)
        print(tails, row, flush=True)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tails", type=int, choices=(2, 4), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reserve", action="store_true")
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.tails, reserve=args.reserve), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
