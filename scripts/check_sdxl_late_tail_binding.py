"""Bind only the conflicting FP32 returns after the SDXL last-reader check."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import PRIORITIES
from sdxl_checkpoint_range_spill import (
    OutputCredit, ReservedCredit, ReservedMigrationCredit, ReservedPorts, ROWS, SpillCalendar, SpillCredit,
    fence_ready_half, summarize,
)
from sdxl_neighbor_range_migration import FragmentCredit
from sdxl_partial_result_release import BATCH, HALF, PRIOR as CREDIT_PRIOR
from sdxl_prefix_queue_observation import ARCHIVE, DEPENDENCY, SOURCE_CHANNELS, run, signature
from sdxl_shortcut_layer_calendar import TILE


class BindCalendar(SpillCalendar):
    destination_guard = None

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        job = super().add(resource, amount, kind, *dependencies, self.destination_guard, ticks=ticks)
        if kind == "tail_destination_guard":
            self.destination_guard = job
        return job

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        guards = [i for i, t in enumerate(self.tasks) if t[2] == "tail_destination_guard"]
        guard, = guards
        cutoff = finished[guard]
        prefix = [(self.tasks[i][:3], started[i], min(cutoff, finished[i]))
                  for i in range(len(self.tasks)) if started[i] < cutoff
                  and not self.tasks[i][0].startswith("neighbor_clock_")]
        self.markers["tail_guard"] = cutoff
        self.markers["tail_prefix"] = sha256(str(prefix).encode()).hexdigest()
        writes = [i for i, t in enumerate(self.tasks) if t[2] == "tail_resident_write"]
        if writes:
            assert len(writes) == 2
            assert all(self.markers["conflict_retired"] <= started[i] for i in writes)
            self.markers["tail_writes"] = [finished[i] for i in writes]


class ReservedBindCalendar(ReservedPorts, BindCalendar):
    pass


@dataclass(frozen=True)
class BindCredit(OutputCredit):
    reserved: bool = False

    @property
    def calendar(self):
        return ReservedBindCalendar if self.reserved else BindCalendar

    def release(self, cal):
        retired = super().release(cal)
        if self.reserved:
            stores = [i for i, task in enumerate(cal.tasks) if task[2] == "neighbor_vector_store"]
            fence_ready_half(cal, stores[TILE // (2 * BATCH) - 1])
        return retired


def stock(contract, dma, tails, templates, fixture):
    ready = fixture.index(0)
    rows = {}
    candidates = {}
    for template in templates:
        pair = template[2] == (False, False)
        for reserved in (False, True):
            credit_cls = ReservedCredit if reserved else SpillCredit
            move_cls = ReservedMigrationCredit if reserved else FragmentCredit
            for policy in PRIORITIES:
                for order in ("ready", "conflict", "disjoint"):
                    first = ready if order == "ready" else int(order == "disjoint")
                    if reserved and first != ready:
                        continue
                    for strategy in ("whole", "range", "split", "migrate") if pair else ("whole",):
                        if strategy == "migrate":
                            if reserved and first != 1:
                                continue
                            kwargs = {"protect_first": True} if reserved else {}
                            credits = [move_cls(fixture, first, separate, **kwargs) for separate in (False, True)]
                        elif strategy == "split":
                            credits = [credit_cls(fixture, first, False)]
                        else:
                            base = ReservedCredit if reserved else OutputCredit
                            credits = [base(fixture, first, strategy == "range")]
                        for variant, credit in enumerate(credits):
                            signature = (template, reserved, policy, first, strategy, variant)
                            if signature not in candidates:
                                row = run(contract, dma, tails, template, priorities=(policy,), credit=credit,
                                          checkpoint_tail_rows=ROWS if strategy == "split" else 0)
                                candidates[signature] = None if row is None else summarize(row, strategy, ready)
                            if candidates[signature] is not None:
                                link = (template, reserved, policy, order, strategy, variant)
                                rows[link] = candidates[signature]
    return rows


def binding(contract, dma, tails, template, fixture, reserved, *, hoist=False):
    ready = fixture.index(0)
    credit = BindCredit(fixture, ready, True, reserved=reserved)
    branches = [run(contract, dma, tails, template, priorities=("fifo",), credit=credit,
                    checkpoint_tail_rows=ROWS, bind_tail=target, hoist_producer=hoist)
                for target in ("resident", "spill")]
    assert all(r is not None for r in branches)
    event = branches[1]["events"]
    release = event["conflict_retired"]
    gate = event["tail_guard"]
    other = branches[0]["events"]
    assert other["tail_guard"] == gate and other["tail_prefix"] == event["tail_prefix"]
    available = release <= gate
    if available:
        assert other["conflict_retired"] == release
    else:
        assert other["conflict_retired"] > gate
    picked = 0 if available else 1
    assert branches[0]["result_peak"] + HALF == branches[1]["result_peak"] + 2 * HALF
    outcomes = [summarize(row, name, ready) for row, name in zip(branches, ("resident_late", "split_late"), strict=True)]
    assert outcomes[1]["backing"] - outcomes[0]["backing"] == 2 * HALF
    return dict(guard=gate, release=release, common_prefix=event["tail_prefix"], picked=picked,
                options=outcomes, chosen=outcomes[picked])


def run_case(dma, tails, *, hoist_only=False):
    prior = json.loads(ARCHIVE.read_bytes())["results"]
    profile = next(r for r in prior if r["dma"] == dma and r["tails"] == tails)
    source = json.loads(DEPENDENCY.read_bytes())
    cut = next(c for c in source["cases"] if c["k"] == SOURCE_CHANNELS)
    contract = next(c for c in cut["contracts"] if c["order"] == "channel_first")
    control = json.loads(gzip.decompress(CREDIT_PRIOR.read_bytes()))[f"{dma}-{tails}"]["data"]
    gate = control["decision_gate"]
    worlds = dict(together=(0, 0), conflict_first=(0, gate + 32768),
                  near=(gate + 4096, 0), late=(gate + 32768, 0))
    menu = sorted({signature(x) for x in profile["calendars"]})
    template = (2, (0, tails - 1), (False, False), False, False, True)
    late = {name: {r: binding(contract, dma, tails, template, fixture, r, hoist=hoist_only)
                   for r in (False, True)} for name, fixture in worlds.items()}
    if hoist_only:
        return dict(dma=dma, tails=tails, late=late, original_gate=gate)

    fixed = {name: stock(contract, dma, tails, menu, fixture) for name, fixture in worlds.items()}
    protected = {name: min(r["early"] for r in candidates.values()) for name, candidates in fixed.items()}
    # A companion comparison preserves the earliest output of the best
    # established fixed candidate per fixture rather than adopting the
    # strictly fastest neighbor at the expense of the SDXL tail.
    targets = {name: min(candidates.values(), key=lambda r: (r["finish"], r["early"]))["early"]
               for name, candidates in fixed.items()}
    results = {}
    for title, deadlines in (("fastest_neighbor", protected), ("paired", targets)):
        oracle = {n: min((v for v in rows.values() if v["early"] <= deadlines[n]), key=lambda r: r["finish"])
                  for n, rows in fixed.items()}
        common = set.intersection(*(set(k for k, row in rows.items() if row["early"] <= deadlines[name])
                                    for name, rows in fixed.items()))
        chosen = min(common,
                     key=lambda k: (max(fixed[n][k]["finish"] - oracle[n]["finish"] for n in worlds),
                                    sum(fixed[n][k]["finish"] - oracle[n]["finish"] for n in worlds), k),
                     default=None)
        cases = {}
        for n in worlds:
            options = late[n]
            static = fixed[n].get(chosen) if chosen else None
            cases[n] = dict(oracle=oracle[n], static=static, early_limit=deadlines[n],
                            late={str(policy): dict(**row, meets_early=row["chosen"]["early"] <= deadlines[n])
                                  for policy, row in options.items()})
        results[title] = dict(common=chosen, cases=cases)
    return dict(dma=dma, tails=tails, results=results, original_gate=gate,
                sources={p.parent.name: sha256(p.read_bytes()).hexdigest() for p in (CREDIT_PRIOR, ARCHIVE, DEPENDENCY)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dma", type=int, choices=(32, 128), required=True)
    parser.add_argument("--tails", type=int, choices=(2, 4), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hoist-only", action="store_true")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run_case(args.dma, args.tails, hoist_only=args.hoist_only), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
