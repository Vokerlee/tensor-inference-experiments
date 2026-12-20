"""Price a finite transfer of argument space between adjacent QKV weight groups."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import PRIORITIES, Shape
from residual_layer_placement import ARGUMENT_CAPACITY, BANK_WORD, FP32_WORD, RHS_BLOCK, groups
from sana_native_receiver import phased_tail
from sana_ordered_consumer import INPUT, REPORTS, TIMED
from sana_qkv_lease_reuse import ObservedCalendar
from sana_retained_qkv import OUTPUT_SLOTS, PARENT, build_calendar, projection_reservation


PRIOR = REPORTS / "2026-12-20-sana-qkv-lease-reuse/result.json.gz"
COPY_RATE = 256


class BoundaryCalendar(ObservedCalendar):
    def __init__(self, dma, result, rhs, quota):
        super().__init__(dma, result, rhs, quota)
        self.rates["argument"] = COPY_RATE
        self.exchanges = []
        self.qkv_lhs_hits = []

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        for last_reader, replacement in self.exchanges:
            assert finished[last_reader] <= started[replacement]
        assert len(self.exchanges) == 18


class Exchange:
    """Visit two edge tiles together and relinquish one K128 address at a time."""

    def __init__(self, cal, shape, retained, start, tile, panel_group, copied):
        assert (shape.rows, shape.panels, tile, panel_group, OUTPUT_SLOTS) == (1024, 9, 128, 6, 2)
        self.cal = cal
        self.retained = retained
        self.rows = tile
        self.k = shape.panels
        self.count = 3 * self.k
        self.tiles = tuple(range(0, shape.rows, tile))
        self.group = panel_group
        self.copied = copied
        self.matrix = self.pull = start
        self.out_slots = [start] * OUTPUT_SLOTS
        self.slot_cursor = 0

    def load_tile(self, tile, dependency, stripe=False):
        rows = max(0, min(self.rows, self.retained - tile))
        width = BANK_WORD if stripe else BANK_WORD * self.k
        local = self.cal.add("result", rows * width, "retained_norm_load", dependency) if rows else None
        external = None
        if rows != self.rows:
            amount = (self.rows - rows) * width
            charge = (amount + self.cal.rates["dma"] - 1) // self.cal.rates["dma"] + 1 if stripe else None
            external = self.cal.add("dma", amount, "qkv_lhs", dependency, ticks=charge)
        return local, external

    def add_rhs(self, *deps):
        return self.cal.add("dma", RHS_BLOCK, "qkv_rhs", *deps,
                            ticks=(RHS_BLOCK + self.cal.rates["dma"] - 1) // self.cal.rates["dma"] + 1)

    def start_group(self, first_input):
        self.group_gate = (self.matrix, first_input[1])
        self.weights = [self.add_rhs(*self.group_gate)]
        self.first_setup = None

    def weight(self, index):
        while index >= len(self.weights):
            self.weights.append(self.add_rhs(*self.group_gate, self.weights[-1], self.first_setup))
        return self.weights[index]

    def reserve_output(self):
        slot = self.slot_cursor % OUTPUT_SLOTS
        self.slot_cursor += 1
        return slot, self.out_slots[slot]

    def issue(self, weight, ready, feedback=None):
        setup = self.cal.add("matrix", RHS_BLOCK, "qkv_program", self.matrix, weight, *ready, feedback)
        if self.first_setup is None:
            self.first_setup = setup
        self.matrix = self.cal.add("matrix", self.rows * BANK_WORD, "qkv_issue", setup, ticks=self.rows)
        return self.matrix

    def output(self, tile, slot, returned):
        cast = self.cal.add("vector", self.rows * BANK_WORD, "qkv_cast", returned, ticks=self.rows)
        store = self.cal.add("dma", self.rows * BANK_WORD, "qkv_store", cast)
        self.out_slots[slot] = store
        self.cal.qkv_tile_writes.setdefault(tile, []).append(store)

    def full(self, tile, ready, local_panel):
        slot, free = self.reserve_output()
        for k in range(self.k):
            weight = self.weight(local_panel * self.k + k)
            deps = (*ready, self.pull, free) if k == 0 else ()
            self.issue(weight, deps)
        self.pull = self.cal.add("result", self.rows * FP32_WORD, "qkv_return", self.matrix)
        self.output(tile, slot, self.pull)

    def swap(self, old_last_reader, captured):
        if self.copied:
            fetch = self.cal.add("argument", RHS_BLOCK, "exchange_copy_read", old_last_reader, captured)
            reused = self.cal.add("argument", RHS_BLOCK, "exchange_copy_store", fetch)
            self.exchanges(old_last_reader, reused)
        else:
            reused = self.cal.add("argument", 0, "exchange_address_commit", old_last_reader, captured, ticks=0)
            self.exchanges(old_last_reader, reused)
        return reused

    def exchanges(self, old_last_reader, reused):
        self.cal.exchanges.append((old_last_reader, reused))

    def pair(self, first, second, operands, local_panel, *, closing_group):
        slots, free = zip(*(self.reserve_output() for _ in range(2)), strict=True)
        resident = [None, None]
        released = self.matrix
        renamed = []
        for k in range(self.k):
            if closing_group:
                weight = self.weight(k)
                staged = self.load_tile(second, released, stripe=True)
            else:
                weight = self.add_rhs(*self.group_gate, released)
                staged = operands[1]
            for i, tile in enumerate((first, second)):
                storage = operands[0] if i == 0 else staged
                if k:
                    feedback = self.cal.add("result", self.rows * FP32_WORD, "exchange_feedback_read", resident[i])
                else:
                    feedback = free[i]
                task = self.issue(weight, storage, feedback)
                if k == self.k - 1:
                    self.pull = self.cal.add("result", self.rows * FP32_WORD, "qkv_return", task)
                    self.output(tile, slots[i], self.pull)
                else:
                    resident[i] = self.cal.add("result", self.rows * FP32_WORD, "exchange_feedback_store", task)
            released = self.swap(task, self.cal.join(*staged) if closing_group else weight)
            renamed.append(released)
        if not closing_group:
            assert len(self.weights) == local_panel * self.k
            self.weights.extend(renamed)
        return self.cal.join(*renamed), None

    def seen(self, tile):
        self.cal.qkv_lhs_hits.append((tile, tile + self.rows))

    def run(self):
        before, penultimate, last = self.tiles[:-2], self.tiles[-2], self.tiles[-1]
        first_input = self.load_tile(before[0], self.matrix)
        self.start_group(first_input)
        for i, tile in enumerate(before):
            ready = first_input if i == 0 else self.load_tile(tile, self.matrix)
            for panel in range(self.group):
                self.full(tile, ready, panel)
        left = self.load_tile(penultimate, self.matrix)
        right = self.pair(penultimate, last, (left, (None, None)), 0, closing_group=True)
        for tile, ready in ((penultimate, left), (last, right)):
            for panel in range(1, self.group):
                self.full(tile, ready, panel)

        self.seen(last)
        self.seen(penultimate)
        self.start_group(right)
        for tile, ready in ((last, right), (penultimate, left)):
            for panel in range(self.group - 1):
                self.full(tile, ready, panel)
        self.pair(penultimate, last, (left, right), self.group - 1, closing_group=False)
        for tile in reversed(before):
            ready = self.load_tile(tile, self.matrix)
            for panel in range(self.group):
                self.full(tile, ready, panel)
        carried = ready
        for epoch, (start, stop) in enumerate(groups(self.count - 2 * self.group, self.group), start=2):
            order = self.tiles if epoch % 2 == 0 else self.tiles[::-1]
            self.seen(order[0])
            self.start_group(carried)
            for i, tile in enumerate(order):
                ready = carried if i == 0 else self.load_tile(tile, self.matrix)
                for panel in range(stop - start):
                    self.full(tile, ready, panel)
            carried = ready


def program(cal, shape, retained, start, tile, group, *, copied):
    Exchange(cal, shape, retained, start, tile, group, copied).run()


def evaluate(ports_filter):
    files = PRIOR, TIMED, INPUT, PARENT
    docs = {p: p.read_bytes() for p in files}
    previous = json.loads(gzip.decompress(docs[PRIOR]))
    timed, source, priced = (json.loads(docs[p]) for p in (TIMED, INPUT, PARENT))
    shape = Shape(**next(r["shape"] for r in source["results"]["sana"]
                         if r["core_vectors"] == 128 and r["dma_profile"] == "rolling_lhs"))
    profile, = (r for r in timed["results"] if r["ports"] == ports_filter)
    archived, = (r for r in previous["results"] if r["ports"] == ports_filter)
    plan_by_name = {r["order"]: r for r in timed["plans"]}
    comparison = {r["order"]: r for r in profile["comparison"]}
    tail = phased_tail(shape, priced["geometry"], profile)
    reference = archived["findings"]["best"]["one_tile_turn_reuse"]
    deadline = reference["tile_zero"]
    base, _ = projection_reservation(128, tail["panel_group"], shape.panels)
    scratch = 128 * BANK_WORD
    assert ARGUMENT_CAPACITY - base == scratch == RHS_BLOCK
    options = []
    for old in archived["records"]:
        # Match the winning argument-only control and all other original
        # exact upstream layouts, without searching a second tiling family.
        if old["mode"] != "one_tile_turn_reuse":
            continue
        for copied in (False, True):
            cal, _, suffix, retained, reserved, args = build_calendar(
                shape, plan_by_name[old["order"]], comparison[old["order"]], profile, tail,
                old["quota"], bool(old["retained"]), calendar_type=BoundaryCalendar,
                qkv_builder=program, qkv_route={"copied": copied},
            )
            assert args == base and args + scratch <= ARGUMENT_CAPACITY
            assert reserved + retained * shape.panels * BANK_WORD == old["result_bytes"]
            assert cal.bytes["qkv_rhs"] == old["reads"]["qkv_rhs"]
            assert sum(old["reads"][key] - cal.bytes[key]
                       for key in ("qkv_lhs", "retained_norm_load")) == 128 * shape.panels * BANK_WORD
            assert len(cal.qkv_lhs_hits) == 5
            assert cal.bytes["exchange_copy_store"] == cal.bytes["exchange_copy_read"] == 18 * RHS_BLOCK * copied
            calendars = [cal.simulate(p) for p in PRIORITIES]
            for row in calendars:
                row.update(export=row["finish"] + suffix, compliant=row["tile_zero"] <= deadline)
            options.append(dict(copied=copied, order=old["order"], quota=old["quota"], retained=retained,
                                argument_peak=args + scratch, result_peak=old["result_bytes"],
                                calendars=calendars, traffic=dict(cal.bytes)))
    summaries = {}
    for copied in (False, True):
        modes = [row for opt in options if opt["copied"] == copied for row in opt["calendars"]]
        winner = min(modes, key=lambda row: row["export"])
        compliant = min((row for row in modes if row["compliant"]), key=lambda row: row["export"], default=None)
        summaries[str(copied)] = dict(fastest=winner, matched_deadline=compliant)
        print(ports_filter, copied, winner["export"], winner["tile_zero"],
              None if compliant is None else compliant["export"], flush=True)
    return dict(ports=ports_filter, baseline=reference, summaries=summaries, options=options,
                base_argument_bytes=base, scratch_bytes=scratch,
                inputs={p.parent.name: sha256(docs[p]).hexdigest() for p in files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ports", choices=("narrow", "wide"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.ports), indent=2) + "\n")


if __name__ == "__main__":
    main()
