"""Move only the live overlapping shortcut bytes before a second SDXL checkpoint."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import PRIORITIES
from sdxl_partial_result_release import ARGUMENT_SCRATCH, BATCH, BYTES, HALF, RangeCalendar, RangeCredit
from sdxl_prefix_queue_observation import ARCHIVE, DEPENDENCY, SOURCE_CHANNELS, run, signature
from sdxl_shortcut_layer_calendar import ARGUMENT_CAPACITY, PACKED_WORD, RESULT_CAPACITY, ROOT, TILE


REPORT = ROOT / "reports/statistics/2026-12-20-range-ownership-handoff/sdxl.json.gz"
FRAGMENT = BYTES // 2
INSPECT = 16


class MigrationCalendar(RangeCalendar):
    def __init__(self, dma, result, rhs):
        super().__init__(dma, result, rhs)
        self.migration = []
        self.neighbor = {}

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        regions = []
        for offset, size, read, stored, reload in self.migration:
            assert self.tasks[read][2] == "fragment_result_read"
            assert self.tasks[stored][2] == "fragment_global_store"
            assert self.tasks[reload][2] == "fragment_global_reload"
            assert finished[read] <= started[stored] and finished[stored] <= started[reload]
            assert 0 <= offset < HALF and offset + size <= HALF
            regions.append((offset, offset + size))
        assert sorted(regions) == [(i, i + FRAGMENT) for i in range(0, HALF, FRAGMENT)]
        for name, items in self.neighbor.items():
            first, final = items[0], items[-1]
            self.markers[name] = (started[first], finished[final])


class NeighborCalendar(RangeCalendar):
    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        stores = [i for i, (_, _, name, _) in enumerate(self.tasks) if name == "neighbor_vector_store"]
        half = TILE // (2 * BATCH)
        assert len(stores) == 2 * half
        self.markers["first_neighbor_half_store"] = finished[stores[half - 1]]


@dataclass(frozen=True)
class ObservedRange(RangeCredit):
    calendar = NeighborCalendar


@dataclass(frozen=True)
class FragmentCredit:
    ready_at: tuple[int, int]
    first: int
    # True models a single paid 4 KiB stage beside the unchanged neighbor
    # scratch. A shared stage reuses that scratch and gates its reader.
    separate: bool = True
    observe_entry: bool = False
    protect_first: bool = False
    inspect: int = 0
    hold: int = 0

    calendar = MigrationCalendar
    base_capacity = RESULT_CAPACITY - 2 * HALF
    partial = True
    conflict = 0

    @property
    def argument_scratch(self):
        return ARGUMENT_SCRATCH + (FRAGMENT if self.separate else 0)

    def release(self, cal):
        ready = []
        for half, tick in enumerate(self.ready_at):
            resource = f"neighbor_clock_{half}"
            cal.rates[resource] = 1
            ready.append(cal.add(resource, 0, "neighbor_operand_published", ticks=tick))
        def serve(half, scratch_free, jobs=()):
            events = []
            for offset in range(0, HALF, BYTES):
                load = cal.add("dma", BYTES, "neighbor_main_load", ready[half], scratch_free)
                if half:
                    read = cal.add("result", BYTES, "neighbor_shortcut_read", ready[half], scratch_free)
                else:
                    reloaded = []
                    for i, captured, stored in jobs[offset // FRAGMENT:(offset + BYTES) // FRAGMENT]:
                        part = cal.add("dma", FRAGMENT, "fragment_global_reload", ready[half], scratch_free, stored)
                        cal.migration.append((i, FRAGMENT, captured, stored, part))
                        reloaded.append(part)
                    read = cal.join(*reloaded)
                events.append(load)
                entered = cal.add("argument", 2 * BYTES, "neighbor_arg_io", load, read)
                operands = cal.add("argument", 2 * BYTES, "neighbor_arg_io", entered)
                joined = cal.add("vector", 0, "neighbor_join", operands, ticks=2 * BATCH + 1)
                staged = cal.add("argument", BYTES, "neighbor_arg_io", joined)
                egress = cal.add("argument", BYTES, "neighbor_arg_io", staged)
                scratch_free = cal.add("dma", BYTES, "neighbor_vector_store", egress)
            cal.neighbor[f"neighbor_half_{half}"] = (events[0], scratch_free)
            return read, scratch_free

        wait = cal.add("vector", 0, "fragment_entry_check", ticks=INSPECT) if self.observe_entry else None
        retired = {}
        if self.protect_first:
            assert self.first == 1 and self.ready_at[1] == 0
            retired[1], wait = serve(1, wait)

        jobs = []
        for i in range(0, HALF, FRAGMENT):
            read = cal.add("result", FRAGMENT, "fragment_result_read", wait)
            written = cal.add("argument", FRAGMENT, "fragment_arg_write", read)
            accessed = cal.add("argument", FRAGMENT, "fragment_arg_read", written)
            wait = cal.add("dma", FRAGMENT, "fragment_global_store", accessed)
            jobs.append((i, read, wait))
        # The final source range is free at completion of its last read.
        # Its saved value is still protected inside the migration scratch.
        release = cal.add("vector", 0, "conflict_retired", jobs[-1][1], ticks=0)

        scratch_free = None if self.separate else wait
        for half in (self.first, 1 - self.first):
            if half not in retired:
                retired[half], scratch_free = serve(half, scratch_free, jobs)
        cal.add("vector", 0, "neighbor_retired", *retired.values(), ticks=0)
        assert cal.bytes["neighbor_shortcut_read"] == HALF
        assert all(cal.bytes[key] == HALF for key in ("fragment_result_read", "fragment_global_store",
                                                      "fragment_global_reload", "fragment_arg_read",
                                                      "fragment_arg_write"))
        assert cal.bytes["neighbor_main_load"] == cal.bytes["neighbor_vector_store"] == 2 * HALF
        assert cal.bytes["neighbor_arg_io"] == 12 * HALF
        return release


def verify_archived(contract, dma, tails, archived):
    inputs = tuple(archived["readies"])
    for kind, partial in (("full", False), ("partial", True)):
        old = archived[kind]
        candidates = [run(contract, dma, tails, signature(old), credit=RangeCredit(inputs, first, partial),
                          priorities=(old["policy"],)) for first in (0, 1)]
        assert any(row and row["completions_sha256"] == old["completions_sha256"] for row in candidates)
    return inputs


def evaluate(ports, tails):
    prior, report, sources = (p.read_bytes() for p in (ARCHIVE, REPORT, DEPENDENCY))
    earlier = json.loads(gzip.decompress(report))[f"{ports}-{tails}"]
    assert earlier["parent"] == sha256(prior).hexdigest()
    imported = earlier["data"]
    old_profile, = (r for r in json.loads(prior)["results"] if (r["dma"], r["tails"]) == (ports, tails))
    cut, = (c for c in json.loads(sources)["cases"] if c["k"] == SOURCE_CHANNELS)
    contract = next(c for c in cut["contracts"] if c["order"] == "channel_first")
    address = imported["address"]
    overlap = max(address["neighbor"][0], address["extension"][0]), min(
        address["neighbor"][1], address["extension"][1],
    )
    assert overlap[1] - overlap[0] == HALF and overlap[0] == address["neighbor"][0]
    templates = sorted({signature(x) for x in old_profile["calendars"] if x["spilled"] == [False, False]})
    assert templates
    spill_templates = sorted({signature(x) for x in old_profile["calendars"] if x["spilled"] == [False, True]})
    output = []
    calibration = None
    for key in ("together", "conflict_first", "conflict_last"):
        archive = imported["cases"][key]
        fixture = verify_archived(contract, ports, tails, archive)
        rows = []
        for template in templates:
            for first in (0, 1):
                for priority in PRIORITIES:
                    for separate in (False, True):
                        candidate = run(contract, ports, tails, template,
                                        credit=FragmentCredit(fixture, first, separate), priorities=(priority,))
                        assert candidate["argument_peak"] <= ARGUMENT_CAPACITY
                        events = candidate["events"]
                        assert events["conflict_retired"] <= events["second_result_credit"][0]
                        rows.append(dict(first=first, separate=separate, **candidate))
        choices = {separate: min((r for r in rows if r["separate"] == separate), key=lambda r: r["finish"])
                   for separate in (False, True)}
        best = min(choices.values(), key=lambda r: r["finish"])
        full_spill = min((row for template in spill_templates for first in (0, 1)
                         for priority in PRIORITIES
                         if (row := run(contract, ports, tails, template,
                                       credit=RangeCredit(fixture, first, False), priorities=(priority,))) is not None),
                         key=lambda r: r["finish"])
        if key == "together":
            calibration = best
        # Freeze the placement, scratch mode and queue priority on the
        # simultaneous fixture. Only the absent entry descriptor triggers
        # relocation on the held late fixture; its time is never predicted.
        guarded = protected = ready_first = None
        if fixture[0] > 0:
            baseline = archive["optimum"]
            partial = baseline["spilled"] == [False, False] and baseline["finish"] == archive["partial"]["finish"]
            ready_first = run(contract, ports, tails, signature(baseline), priorities=(baseline["policy"],),
                              credit=ObservedRange(fixture, 1, partial))
            guarded = run(contract, ports, tails, signature(calibration), priorities=(calibration["policy"],),
                          credit=FragmentCredit(fixture, 1, calibration["separate"], observe_entry=True))
            protected = run(contract, ports, tails, signature(calibration), priorities=(calibration["policy"],),
                            credit=FragmentCredit(fixture, 1, calibration["separate"],
                                                  observe_entry=True, protect_first=True))
            assert protected["events"]["neighbor_half_1"][1] <= protected["events"]["conflict_retired"]
        print(ports, tails, key, archive["full"]["finish"], archive["partial"]["finish"],
              choices[False]["finish"], choices[True]["finish"],
              None if guarded is None else guarded["finish"], flush=True)
        output.append(dict(fixture=key, producer_ready=fixture,
                           whole=archive["full"], range=archive["partial"], full_spill=full_spill,
                           original_best=archive["optimum"],
                           migrations=rows, shared_scratch=choices[False], extra_scratch=choices[True],
                           best=best, guarded=guarded, protected=protected, ready_first=ready_first))
    return dict(dma=ports, tails=tails, addresses=address, overlap=overlap,
                report_sha256=sha256(report).hexdigest(), records=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dma", type=int, choices=(32, 128), required=True)
    parser.add_argument("--tails", type=int, choices=(2, 4), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.dma, args.tails), indent=2) + "\n")


if __name__ == "__main__":
    main()
