"""Allocate one persistent shortcut budget across an SDXL spatial barrier."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from residual_k_service_calendar import Calendar
from sdxl_shortcut_layer_calendar import replay
from sdxl_shortcut_retention_frontier import MIB, ROOT, TILE


FRONTIER = ROOT / "reports/statistics/2026-12-20-sdxl-shortcut-frontier/result.json"
PRIOR = ROOT / "reports/statistics/2026-12-20-sdxl-shortcut-layer-calendar/result.json"
QUOTAS = (0, 8, 16, 32, 48, 64)
DMA = 32


class PhaseCalendar(Calendar):
    """Audit the split used to recompose tasks across the common barrier."""

    def simulate(self, policy, capture_rows=False):
        result = super().simulate(policy, capture_rows)
        return dict(**result, before_fence=self.fence_tick, after_fence=result["finish"] - self.fence_tick)

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        fence, = (i for i, task in enumerate(self.tasks) if task[2] == "spatial_fence")
        self.fence_tick = finished[fence]
        assert max(finished[:fence]) <= self.fence_tick <= min(started[fence+1:])


@dataclass(frozen=True)
class Placement:
    bytes: int
    ticks: int
    before: int
    counts: tuple[int, ...]


def pareto(plans):
    best = {}
    for plan in plans:
        incumbent = best.get(plan.bytes)
        if incumbent is None or (plan.ticks, plan.before) < (incumbent.ticks, incumbent.before):
            best[plan.bytes] = plan
    frontier = []
    for plan in sorted(best.values(), key=lambda p: p.bytes):
        if not frontier or plan.ticks < frontier[-1].ticks:
            frontier.append(plan)
    return frontier


def combine(left, right, cap):
    candidates = (
        Placement(a.bytes + b.bytes, a.ticks + b.ticks, a.before + b.before,
                  tuple(x + y for x, y in zip(a.counts, b.counts, strict=True)))
        for a in left for b in right if a.bytes + b.bytes <= cap
    )
    return pareto(candidates)


def allocation_frontier(menu, layers, cap):
    assert layers and layers & (layers - 1) == 0
    one = pareto(Placement(row["reserved"], row["finish"], row["before_fence"],
                           tuple(int(j == i) for j in range(len(menu)))) for i, row in enumerate(menu))
    frontier = one
    for _ in range(layers.bit_length() - 1):
        frontier = combine(frontier, frontier, cap)
    return one, frontier


def verify_small_search(one):
    exact = pareto(
        Placement(sum(p.bytes for p in choices), sum(p.ticks for p in choices),
                  sum(p.before for p in choices),
                  tuple(sum(amounts) for amounts in zip(*(p.counts for p in choices), strict=True)))
        for choices in product(one, repeat=4)
    )
    doubled = combine(combine(one, one, float("inf")), combine(one, one, float("inf")), float("inf"))
    assert [(p.bytes, p.ticks) for p in exact] == [(p.bytes, p.ticks) for p in doubled]


def serialize(plan, menu):
    used = [(row, count) for row, count in zip(menu, plan.counts, strict=True) if count]
    assert sum(count * row["reserved"] for row, count in used) == plan.bytes
    assert sum(count * row["finish"] for row, count in used) == plan.ticks
    assert sum(count * row["before_fence"] for row, count in used) == plan.before
    support = [dict(count=count, tile_case=i) for i, count in enumerate(plan.counts) if count]
    return dict(persistent_bytes=plan.bytes, ticks=plan.ticks, before_fence=plan.before,
                after_fence=plan.ticks-plan.before, tile_counts=support)


def archived_counts(prior):
    return {tuple(row["static_counts"]) for profile in prior["cases"] if profile["dma"] == DMA
            for row in profile["candidates"]}


def tile_menu(cut, reader, prior):
    limit = TILE * cut["n"] * 2
    counts = {
        (early, pr, raw)
        for early in range(0, TILE + 1, 256)
        for pr in range(0, early + 1, 256)
        for raw in range(0, TILE - early + 1, 256)
        if 2 * (pr * cut["n"] + raw * cut["k"]) <= limit
    }
    if cut["k"] == 512:
        counts |= archived_counts(prior)
    menu = []
    for (early, pr, raw), order, late in product(sorted(counts), ("early_first", "main_first"), (True, False)):
        static = dict(early=early, projected_resident=pr, raw_resident=raw)
        result = replay(cut, DMA, reader, limit, static, order, late, calendar_type=PhaseCalendar)
        if result is not None:
            menu.append(result)
    if cut["k"] == 512:
        available = {(tuple(row["static_counts"]), row["order"], row["late_runs_first"]): row for row in menu}
        for profile in prior["cases"]:
            if (profile["dma"], profile["reader"]) != (DMA, reader):
                continue
            for old in profile["candidates"]:
                current = available[tuple(old["static_counts"]), old["order"], old["late_runs_first"]]
                assert current["completions_sha256"] == old["completions_sha256"]
    return menu


def compare(cut, reader, prior):
    menu = tile_menu(cut, reader, prior)
    layers = cut["rows"] // TILE
    one, frontier = allocation_frontier(menu, layers, max(QUOTAS) * MIB)
    verify_small_search(one)
    late_menu = [row for row in menu if row["static_counts"][0] == 0]
    _, late = allocation_frontier(late_menu, layers, max(QUOTAS) * MIB)
    summary = []
    for quota in QUOTAS:
        cap = quota * MIB
        pooled = min((p for p in frontier if p.bytes <= cap), key=lambda p: (p.ticks, p.bytes))
        uniform = min((p for p in one if p.bytes * layers <= cap), key=lambda p: (p.ticks, p.bytes))
        fixed = Placement(uniform.bytes * layers, uniform.ticks * layers, uniform.before * layers,
                          tuple(n * layers for n in uniform.counts))
        late_only = min((p for p in late if p.bytes <= cap), key=lambda p: (p.ticks, p.bytes))
        assert pooled.ticks <= min(fixed.ticks, late_only.ticks)
        assert sum(pooled.counts) == sum(fixed.counts) == sum(late_only.counts) == layers
        row = dict(quota_mib=quota, pooled=serialize(pooled, menu), uniform=serialize(fixed, menu),
                   late_only=serialize(late_only, late_menu))
        summary.append(row)
        print(cut["k"], reader, quota, row["pooled"]["ticks"], row["uniform"]["ticks"], row["late_only"]["ticks"],
              row["pooled"]["persistent_bytes"], flush=True)
    return dict(cut=cut["name"], k=cut["k"], n=cut["n"], reader=reader, cohorts=layers,
                candidates=menu, late_candidate_indices=[menu.index(row) for row in late_menu],
                frontier_size=len(frontier), profiles=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = PRIOR.read_bytes()
    cuts = json.loads(FRONTIER.read_bytes())["cuts"]
    results = [compare(cut, reader, json.loads(prior)) for cut in cuts for reader in (0, 256)]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(status="complete", previous_sha256=sha256(prior).hexdigest(),
                                          dma=DMA, results=results), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
