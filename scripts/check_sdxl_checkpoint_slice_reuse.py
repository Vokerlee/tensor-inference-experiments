"""Audit exact SDXL checkpoint returns at a finer last-reader boundary."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path

from check_sdxl_late_tail_binding import ARCHIVE, CREDIT_PRIOR, DEPENDENCY, ROWS, SOURCE_CHANNELS
from residual_k_service_calendar import PRIORITIES
from sdxl_checkpoint_range_spill import OutputCalendar, OutputCredit, ReservedPorts, fence_ready_half, summarize
from sdxl_partial_result_release import BATCH, BYTES, HALF
from sdxl_prefix_queue_observation import run
from sdxl_shortcut_layer_calendar import CHUNK, PARTIAL_WORD, RESULT_CAPACITY, ROOT, TILE


ARCHIVED = ROOT / "reports/statistics/2026-12-20-sdxl-late-tail-binding/result.json.gz"
SLICE = HALF // 2
RETURN = CHUNK * PARTIAL_WORD
SOURCE_READS = SLICE // BYTES
SLICES = {
    "coarse": (0, 1),
    "slices": (0, 1),
    "keep_first": (0, None),
    "spill_first": (None, 0),
    "spill_both": (None, None),
}


class SliceCalendar(OutputCalendar):
    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        returns = []
        gates = set(self.tail_slots)
        for i, (lane, _, kind, deps) in enumerate(self.tasks):
            if kind.startswith("tail_reuse_slot_"):
                slot = int(kind.removeprefix("tail_reuse_slot_"))
                assert slot in gates
                gates.remove(slot)
                return_task, = (j for j in range(i + 1, len(self.tasks))
                                if i in self.tasks[j][3] and self.tasks[j][2] == "main_return")
                ready = self.tail_actual[slot]
                assert lane == "vector" and finished[ready] <= started[return_task]
                first = RESULT_CAPACITY - 2 * HALF + slot * SLICE
                returns.append(dict(address=first, bytes=SLICE, last_read=finished[ready],
                                    write_start=started[return_task], write_end=finished[return_task]))
        assert not gates
        kinds = ("split_checkpoint_read", "split_checkpoint_spill",
                 "split_checkpoint_reload", "split_checkpoint_restore")
        tasks = [[i for i, t in enumerate(self.tasks) if t[2] == name] for name in kinds]
        assert all(self.bytes[name] == (2 - len(returns)) * SLICE for name in kinds)
        for read, write, load, restore in zip(*tasks, strict=True):
            user, = (i for i, task in enumerate(self.tasks)
                     if restore in task[3] and task[2] == "main_partial_read")
            chain = (read, write, load, restore, user)
            assert all(finished[a] <= started[b] for a, b in zip(chain, chain[1:]))
        assert all(finished[a] <= started[b] for a, b in zip(tasks[1], tasks[0][1:]))
        self.markers["slice_reuse"] = returns
        self.markers["split_backing_bytes"] = self.bytes["split_checkpoint_spill"] + self.bytes["split_checkpoint_reload"]


class ReservedSlice(ReservedPorts, SliceCalendar):
    pass


@dataclass(frozen=True)
class SliceCredit(OutputCredit):
    coarse: bool = False
    reserved: bool = False
    slots: tuple[int, ...] = ()

    @property
    def calendar(self):
        return ReservedSlice if self.reserved else SliceCalendar

    def release(self, cal):
        retired = super().release(cal)
        half = TILE // (2 * BATCH)
        reads = [i for i, task in enumerate(cal.tasks) if task[2] == "neighbor_shortcut_read"]
        assert len(reads) == 2 * half and SOURCE_READS * 2 == half
        first = 0 if self.first == self.conflict else half
        cal.tail_actual = tuple(reads[first + SOURCE_READS * (i + 1) - 1] for i in range(2))
        cal.tail_regions = (retired,) * 2 if self.coarse else cal.tail_actual
        cal.tail_slots = self.slots
        if self.reserved:
            stores = [i for i, task in enumerate(cal.tasks) if task[2] == "neighbor_vector_store"]
            assert self.first == self.ready_at.index(0)
            fence_ready_half(cal, stores[half - 1])
        return retired


def stock_records(prior, profile, label, deadline):
    cases = prior["fenced"][profile]["results"]["fastest_neighbor"]["cases"][label]
    assert cases["early_limit"] == deadline
    entries = [cases["oracle"], cases["static"]]
    for phase in ("fenced", "hoisted"):
        if phase == "hoisted":
            candidates = prior[phase][profile]["late"][label]
        else:
            candidates = cases["late"]
        for row in candidates.values():
            if row["chosen"]["early"] <= deadline:
                entries.append(row["chosen"])
    return [entry for entry in entries if entry is not None]


def winners(rows, references):
    result = {}
    fixtures = {row["fixture"] for row in rows}
    keys = sorted({tuple(row["identity"]) for row in rows})
    for name in fixtures:
        entries = [row for row in rows if row["fixture"] == name and row["early"] <= references[name]["early_limit"]]
        result[name] = min(entries, key=lambda row: (row["finish"], row["backing"]), default=None)
    lookup = {(row["fixture"], tuple(row["identity"])): row for row in rows
              if row["early"] <= references[row["fixture"]]["early_limit"]}
    shared = [(key, [lookup[n, key] for n in sorted(fixtures)]) for key in keys
              if all((n, key) in lookup for n in fixtures)]
    common = min(shared, key=lambda entry: (max(row["finish"] - references[row["fixture"]]["baseline"]["finish"]
                                                 for row in entry[1]), sum(row["finish"] for row in entry[1]), entry[0]),
                 default=None)
    return dict(per_fixture=result, common=common)


def execute(dma, tails):
    assert RETURN == SLICE and ROWS == 2 * CHUNK
    profile = f"sdxl-{dma}-{tails}"
    payload = ARCHIVED.read_bytes()
    archived = json.loads(gzip.decompress(payload))
    prior = archived["fenced"][profile]
    control = json.loads(gzip.decompress(CREDIT_PRIOR.read_bytes()))[f"{dma}-{tails}"]["data"]
    gate = control["decision_gate"]
    assert prior["original_gate"] == gate == archived["hoisted"][profile]["original_gate"]
    worlds = dict(together=(0, 0), conflict_first=(0, gate + 32768),
                  near=(gate + 4096, 0), late=(gate + 32768, 0))
    cut = next(c for c in json.loads(DEPENDENCY.read_bytes())["cases"] if c["k"] == SOURCE_CHANNELS)
    contract = next(c for c in cut["contracts"] if c["order"] == "channel_first")
    template = (2, (0, tails - 1), (False, False), False, False, True)
    candidates, references = [], {}
    for name, fixture in worlds.items():
        deadline = prior["results"]["fastest_neighbor"]["cases"][name]["early_limit"]
        old = stock_records(archived, profile, name, deadline)
        old_best = min(old, key=lambda row: row["finish"])
        references[name] = dict(early_limit=deadline, baseline=old_best,
                                established=prior["results"]["fastest_neighbor"]["cases"][name]["static"])
        for reserved in (False, True):
            firsts = (fixture.index(0),) if reserved else (0, 1)
            for first in firsts:
                for layout, addresses in SLICES.items():
                    slots = tuple(s for s in addresses if s is not None)
                    credit = SliceCredit(fixture, first, True, coarse=layout == "coarse",
                                         reserved=reserved, slots=slots)
                    for policy in PRIORITIES:
                        row = run(contract, dma, tails, template, priorities=(policy,), credit=credit,
                                  checkpoint_tail_rows=ROWS, tail_addresses=addresses, hoist_producer=True)
                        if row is None:
                            continue
                        assert row["result_peak"] <= RESULT_CAPACITY - HALF
                        witnessed = summarize(row, layout, fixture.index(0))
                        assert witnessed["backing"] == (2 - len(slots)) * 2 * SLICE
                        assert len(row["events"]["slice_reuse"]) == len(slots)
                        fixed = dict(**witnessed, fixture=name, first=first,
                                     reused=row["events"]["slice_reuse"])
                        candidates.append(dict(fixed, identity=[layout, reserved, str(first), policy]))
                        # The ready descriptor is visible before issue. A fixed
                        # policy may select its half without knowing the late time.
                        if first == fixture.index(0):
                            candidates.append(dict(fixed, identity=[layout, reserved, "ready", policy]))
    return dict(dma=dma, tails=tails, references=references,
                winners=winners(candidates, references), candidates=candidates,
                archive_sha256=sha256(payload).hexdigest(),
                upstream_sha256=sha256(ARCHIVE.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dma", type=int, choices=(32, 128), required=True)
    parser.add_argument("--tails", type=int, choices=(2, 4), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(execute(args.dma, args.tails), separators=(",", ":")) + chr(10), encoding="utf-8")
