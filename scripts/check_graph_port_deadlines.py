"""Screen static placement menus by deadline-constrained port demand before dispatch."""

import argparse
from collections import Counter, defaultdict
import heapq
from hashlib import sha256
import json
from pathlib import Path

from check_sana_coupled_codec import get, run as sana_replay
from gradient_result_port import BACKING_RATE, TracedCalendar
from gradient_streamed_landing import ARENA, RAW_BYTES, ROOT, exact_source, independent_source, make_calendar, prepare
from result_sram_mandatory_work import stronger_floors


REPORTS = ROOT / "reports" / "statistics"
SANA = REPORTS / "2026-12-20-sana-coupled-codec" / "result.json.gz"
GRADIENT = REPORTS / "2026-12-20-gradient-result-port" / "result.json"
LANDING = REPORTS / "2026-12-20-gradient-streamed-landing" / "result.json"
HOLDOUT = (24, 48, 96)


def port_miss(jobs):
    """Return a missed deadline under preemptive earliest-deadline service."""
    ready = []
    tick = 0
    for release, deadline, duration in sorted(jobs):
        while ready and tick < release:
            due, remaining = heapq.heappop(ready)
            served = min(remaining, release - tick)
            tick += served
            if tick > due or (tick == due and served < remaining):
                return due
            if served < remaining:
                heapq.heappush(ready, (due, remaining - served))
        tick = max(tick, release)
        heapq.heappush(ready, (deadline, duration))
    while ready:
        due, duration = heapq.heappop(ready)
        tick += duration
        if tick > due:
            return due
    return None


def screen(cal, targets, finish=None):
    """Test a relaxation with precedence windows and independent port calendars."""
    tasks = cal.tasks
    ready = []
    for _, duration, _, dependencies in tasks:
        ready.append(duration + max((ready[d] for d in dependencies), default=0))
    due = [finish] * len(tasks)
    for job, deadline in targets:
        due[job] = deadline if due[job] is None else min(due[job], deadline)

    by_port = defaultdict(list)
    for job in reversed(range(len(tasks))):
        resource, duration, name, dependencies = tasks[job]
        if due[job] is None:
            continue
        if ready[job] > due[job]:
            return {"chain": name}
        release = ready[job] - duration
        if duration:
            for port in {resource, *cal.exclusive_accesses.get(job, ())}:
                by_port[port].append((release, due[job], duration))
        upstream = due[job] - duration
        for connection in dependencies:
            if due[connection] is None or upstream < due[connection]:
                due[connection] = upstream
    return {port: miss for port in sorted(by_port)
            if (miss := port_miss(by_port[port])) is not None}


def aggregate_miss(cal, finish):
    work = Counter()
    for i, (resource, ticks, _, _) in enumerate(cal.tasks):
        for port in {resource, *cal.exclusive_accesses.get(i, ())}:
            work[port] += ticks
    return sorted(port for port, count in work.items() if count > finish)


def sanity():
    assert port_miss([(0, 5, 4), (2, 4, 2)]) == 5
    assert port_miss([(0, 6, 3), (2, 4, 2)]) is None
    assert port_miss([(0, 2, 3), (2, 7, 1)]) == 2


def match(schedule, baseline):
    return schedule["completions_sha256"] == baseline["completions_sha256"]


def sana(ports):
    archived = get(SANA)[ports]
    raw = archived["reference"]
    protected = ("raw_export", "tile_zero")
    bound = raw["export"] - 1

    def before_dispatch(cal, suffix):
        raw_exports = [(job, raw["raw_export"]) for job in cal.raw_exports]
        first_tile = [(job, raw["tile_zero"]) for job in cal.qkv_tile_writes[0]]
        finish = bound - suffix
        targets = raw_exports + first_tile
        return dict(aggregate=aggregate_miss(cal, finish), final=screen(cal, (), finish),
                    external=screen(cal, targets), joint=screen(cal, targets, finish))

    new = sana_replay(ports, before_dispatch=before_dispatch)
    cases = []
    for case, old in zip(new["settings"], archived["settings"], strict=True):
        assert all(match(a, b) for a, b in zip(case["schedules"], old["schedules"], strict=True))
        if "screen" not in case:
            continue
        candidates = [s for s in case["schedules"] if s["export"] <= bound
                      and all(s[k] <= raw[k] for k in protected)]
        assert not (case["screen"]["joint"] and candidates)
        cases.append({k: case[k] for k in ("quota", "descriptor", "codec_ticks", "result_bytes", "screen")}
                     | dict(beat_raw=bool(candidates)))
    assert len(cases) == (8 if ports == "narrow" else 4)
    return dict(raw={k: raw[k] for k in (*protected, "export")}, cases=cases)


def frozen_convnext(cohort):
    old = json.loads(GRADIENT.read_bytes())[cohort]
    parent = json.loads(LANDING.read_bytes())
    source = exact_source([parent["cohorts"][0]["offset"]])[0][0] if cohort == "primary" else independent_source()[0]
    prepared = prepare(source)
    controls = {r["result_rate"]: r["candidates"] for r in old}
    cases = []
    for rate in (*sorted(controls), *HOLDOUT):
        layouts = [
            (order, slots, placement, port)
            for order in ("K-major", "row-major")
            for slots in (1, 2)
            for placement in ("prefix", "suffix", "interleaved")
            for port in ("dma", "result")
        ]
        raw = [make_calendar(source, prepared, order, BACKING_RATE, False, slots, placement,
                             result_rate=rate, spill_port=port, calendar_type=TracedCalendar)
               | {"spill_port": port} for order, slots, placement, port in layouts]
        assert all(row["peak"] <= ARENA and raw_result_bound(row) <= 2 * 1024**2 for row in raw)
        raw_best = min(raw, key=lambda row: (row["finish"], row["peak"]))
        finish = raw_best["finish"] - 1
        windows = []

        class GuardedCalendar(TracedCalendar):
            def simulate(self, policy, capture_rows=False):
                if not hasattr(self, "deadline_screen"):
                    self.deadline_screen = dict(aggregate=aggregate_miss(self, finish),
                                               joint=screen(self, (), finish),
                                               prior_floor=stronger_floors(self.tasks, len(self.tasks) - 1)["causal_lower"])
                    windows.append(self.deadline_screen)
                return super().simulate(policy, capture_rows)

        packed = [make_calendar(source, prepared, order, BACKING_RATE, True, slots, "slab",
                                result_rate=rate, calendar_type=GuardedCalendar)
                  | {"spill_port": "dma"}
                  for order in ("K-major", "row-major") for slots in (1, 2)]
        if rate in controls:
            for row, check in zip(raw + packed, ordered_reference(controls[rate], raw + packed), strict=True):
                assert match(row, check)
        for row, window in zip(packed, windows, strict=True):
            assert window["prior_floor"] <= row["finish"]
            assert not (window["joint"] and row["finish"] <= finish and row["peak"] <= ARENA)
        feasible = [row for row in packed if row["peak"] <= ARENA]
        packed_best = min(row["finish"] for row in feasible)
        priced = [w for row, w in zip(packed, windows, strict=True) if row["peak"] <= ARENA]
        cases.append(dict(rate=rate, holdout=rate in HOLDOUT, raw=raw_best["finish"], raw_port=raw_best["spill_port"],
                          packed=packed_best, packed_digest=[r["completions_sha256"] for r in packed],
                          raw_digest=raw_best["completions_sha256"],
                          aggregate_exclusion=all(w["aggregate"] for w in priced),
                          window_exclusion=all(w["joint"] for w in priced),
                          prior_exclusion=all(w["prior_floor"] > finish for w in priced), windows=priced))
    return cases


def raw_result_bound(row):
    early = row["bytes"]["fc2_result"]
    spill = RAW_BYTES * row["spill_count"] if row["spill_port"] == "result" else 0
    return row["bytes"]["gradient_return"] + early + early * (row["traversal"] == "K-major") + spill


def ordered_reference(reference, order):
    def key(row):
        return tuple(row[k] for k in ("traversal", "slots", "placement", "spill_port", "packed"))
    indexed = {key(row): row for row in reference}
    return [indexed[key(row)] for row in order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=("narrow", "wide", "primary", "independent"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sanity()
    is_sana = args.case in ("narrow", "wide")
    result = sana(args.case) if is_sana else frozen_convnext(args.case)
    sources = (SANA,) if is_sana else (GRADIENT, LANDING)
    identity = {p.parent.name: sha256(p.read_bytes()).hexdigest() for p in sources}
    args.output.write_text(json.dumps(dict(case=args.case, result=result, sources=identity),
                                      separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
