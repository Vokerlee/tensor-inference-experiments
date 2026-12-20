"""Model a range-owned residual stripe and a two-panel SDXL claimant."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import PRIORITIES
from sdxl_groupnorm_prefix_window import CreditCalendar, RESULT_CAPACITY
from sdxl_prefix_queue_observation import ARCHIVE, DEPENDENCY, SOURCE_CHANNELS, run, signature
from sdxl_result_slot_credit import OBSERVE, address_contract, relative_choice
from sdxl_shortcut_layer_calendar import ARGUMENT_CAPACITY, PACKED_WORD, ROOT, TILE


PRIOR = ROOT / "reports/statistics/2026-12-20-sdxl-result-slot-credit/result.json.gz"
BATCH = 32
BYTES = BATCH * PACKED_WORD
HALF = TILE // 2 * PACKED_WORD
ARGUMENT_SCRATCH = 3 * BYTES
PORT_TRAFFIC = dict(neighbor_shortcut_read=2 * HALF, neighbor_main_load=2 * HALF,
                    neighbor_vector_store=2 * HALF, neighbor_arg_io=12 * HALF)


class RangeCalendar(CreditCalendar):
    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        for i, (_, _, name, _) in enumerate(self.tasks):
            if name in ("conflict_retired", "neighbor_retired"):
                self.markers[name] = finished[i]


@dataclass(frozen=True)
class RangeCredit:
    ready_at: tuple[int, int]
    first: int
    partial: bool
    conflict: int = 0
    inspect: int = 0

    calendar = RangeCalendar
    base_capacity = RESULT_CAPACITY - 2 * HALF
    hold = 0
    argument_scratch = ARGUMENT_SCRATCH

    def release(self, cal):
        ready = []
        for half, tick in enumerate(self.ready_at):
            clock = f"neighbor_clock_{half}"
            cal.rates[clock] = 1
            ready.append(cal.add(clock, 0, "neighbor_operand_published", ticks=tick))

        scratch_free = None
        retired = {}
        for half in (self.first, 1 - self.first):
            for _ in range(TILE // (2 * BATCH)):
                # Both operands occupy this batch's scratch until addition.
                # A third slice holds the joined output until its DMA store.
                load = cal.add("dma", BYTES, "neighbor_main_load", ready[half], scratch_free)
                read = cal.add("result", BYTES, "neighbor_shortcut_read", ready[half], scratch_free)
                entered = cal.add("argument", 2 * BYTES, "neighbor_arg_io", load, read)
                operands = cal.add("argument", 2 * BYTES, "neighbor_arg_io", entered)
                joined = cal.add("vector", 0, "neighbor_join", operands, ticks=2 * BATCH + 1)
                staged = cal.add("argument", BYTES, "neighbor_arg_io", joined)
                egress = cal.add("argument", BYTES, "neighbor_arg_io", staged)
                scratch_free = cal.add("dma", BYTES, "neighbor_vector_store", egress)
            retired[half] = read
        part = cal.add("vector", 0, "conflict_retired", retired[self.conflict], ticks=0)
        full = cal.add("vector", 0, "neighbor_retired", *retired.values(), ticks=0)
        assert all(cal.bytes[key] == expected for key, expected in PORT_TRAFFIC.items())
        return part if self.partial else full


def queue_orders(rows, first_ready, partial):
    fixed = {(partial, template, str(first), priority): row
             for (template, first, priority), row in rows.items()}
    fixed.update({(partial, template, "first_ready", priority): row
                  for (template, first, priority), row in rows.items() if first == first_ready})
    return fixed


def evaluate(contract, prior, previous_gate):
    dma, tails = prior["dma"], prior["tails"]
    address = address_contract(prior)
    region = address["neighbor"]
    extension = address["extension"]
    assert extension[-1] == region[0] + HALF
    assert extension[-1] + HALF == RESULT_CAPACITY
    assert prior["best"]["pair_resident"]["argument_peak"] + ARGUMENT_SCRATCH <= ARGUMENT_CAPACITY
    layouts = sorted({signature(x) for x in prior["calendars"]})
    worlds = dict(together=(0, 0), conflict_first=(0, previous_gate + 32768),
                  conflict_last=(previous_gate + 32768, 0))
    cases = {}
    static_menu = {}
    for label, fixture in worlds.items():
        modes = {}
        for partial in (False, True):
            rows = {}
            for template in layouts:
                # A subrange token only changes admission of a pair of
                # resident checkpoints. Other routes still share the work.
                if partial and template[2] != (False, False):
                    continue
                for first in (0, 1):
                    for priority in PRIORITIES:
                        row = run(contract, dma, tails, template,
                                  credit=RangeCredit(fixture, first, partial), priorities=(priority,))
                        if row is None:
                            continue
                        events = row["events"]
                        if template[2] == (False, False):
                            assert events["second_result_credit"][0] >= events[
                                "conflict_retired" if partial else "neighbor_retired"]
                        rows[template, first, priority] = row
            modes[partial] = rows
        full, partial = modes[False], modes[True]
        assert min(fixture) == 0
        first_ready = 0 if fixture[0] == 0 else 1
        static_menu[label] = queue_orders(full, first_ready, False)
        static_menu[label].update(queue_orders(partial, first_ready, True))
        baseline = min(full.values(), key=lambda row: row["finish"])
        loan = min(partial.values(), key=lambda row: row["finish"])
        paired = min((row for row in full.values() if row["spilled"] == (False, False)),
                     key=lambda row: row["finish"])
        best = min((baseline, loan), key=lambda row: row["finish"])
        print(tails, dma, label, [r["finish"] for r in (baseline, loan, paired, best)],
              loan["events"]["conflict_retired"], loan["events"]["neighbor_retired"],
              baseline["admissions"], baseline["spilled"], flush=True)
        choices = ((2, (0, tails - 1), (False, False), False, False, True),
                   (2, (0, tails - 1), (False, True), False, False, False))
        credit = RangeCredit(fixture, first_ready, True, inspect=OBSERVE)
        branches = [run(contract, dma, tails, template, credit=credit, priorities=("fifo",))
                    for template in choices]
        assert len({x["events"]["credit_prefix_sha256"] for x in branches}) == 1
        snapshot = branches[0]["events"]
        finish = snapshot["credit_guard"][1]
        free = snapshot["conflict_retired"] <= finish
        # The policy uses the release event only if observed at dispatch.
        assert free == (branches[1]["events"]["conflict_retired"] <= finish)
        causal = branches[0 if free else 1]
        cases[label] = dict(world=label, readies=fixture, full=baseline, full_pair=paired, partial=loan,
                            optimum=best, full_menu_count=len(full), partial_menu_count=len(partial),
                            observed_free=free, causal=causal, branches=branches)
    oracle = {label: row["optimum"] for label, row in cases.items()}
    keys = set.intersection(*(set(rows) for rows in static_menu.values()))
    static = min(keys, key=lambda key: relative_choice(key, static_menu, oracle))
    static_full = min((key for key in keys if not key[0]),
                      key=lambda key: relative_choice(key, static_menu, oracle))
    for label, row in cases.items():
        row["static"] = static_menu[label][static]
        row["static_full"] = static_menu[label][static_full]
        print(tails, dma, label, "causal", row["observed_free"], row["causal"]["finish"],
              "static", row["static"]["finish"], "static_full", row["static_full"]["finish"], flush=True)
    return dict(dma=dma, tails=tails, address=address, scratch=ARGUMENT_SCRATCH,
                static=static, static_full=static_full, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dma", type=int, required=True, choices=(32, 128))
    parser.add_argument("--tails", type=int, required=True, choices=(2, 4))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = ARCHIVE.read_bytes()
    source = DEPENDENCY.read_bytes()
    previous = PRIOR.read_bytes()
    cut, = (c for c in json.loads(source)["cases"] if c["k"] == SOURCE_CHANNELS)
    contract = next(c for c in cut["contracts"] if c["order"] == "channel_first")
    case, = (case for case in json.loads(prior)["results"]
             if case["dma"] == args.dma and case["tails"] == args.tails)
    # Use the archived origin of the late release; no fixture is tuned
    # to the result of the range-released schedules.
    gate = json.loads(gzip.decompress(previous))[f"{args.dma}-{args.tails}"]["data"]["decision_gate"]
    result = evaluate(contract, case, gate)
    args.output.write_text(json.dumps(dict(parent=sha256(prior).hexdigest(),
                                           previous=sha256(previous).hexdigest(), data=result),
                                      separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
