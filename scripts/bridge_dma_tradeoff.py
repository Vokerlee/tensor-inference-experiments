"""Compare a direct BF16 bridge and an equal increment to backing DMA."""

import argparse
import gzip
import json
from pathlib import Path

from dual_sram_grants import PORTS, audit, calendars, clearance, ports, priority_schedule, reserved_schedule
from gradient_addressed_bridge import STREAMED, exact_source, make_calendar, prepare
from result_port_arrival_phase import GRADIENT_HANDOFF, FrozenService, GradientControl, gradient, sana
from result_port_burst_contract import BURSTS, PHASE_DIVISOR, SHARE_DIVISOR
from sana_qkv_coupled_transfer import MODES, PARENT, RETAINED, PRIORITIES, build_calendar, coupled_schedule
from result_port_arrival_phase import INPUT, TIMED, TILE, SanaBridge, Shape, phased_tail


class RecordedGradient(GradientControl):
    def __init__(self, dma, result, rhs):
        super().__init__(dma, result, rhs)
        self.lhs_limit = 2
        self.traces = {}

    def simulate(self, policy, capture_rows=False):
        result = super().simulate(policy, capture_rows)
        self.traces[policy] = self.trace
        return result


def gradient_menu():
    rows, _ = exact_source([json.loads(STREAMED.read_bytes())["cohorts"][0]["offset"]])
    source, = rows
    prepared = prepare(source)
    archive = json.loads(gzip.decompress(GRADIENT_HANDOFF.read_bytes()))
    cohort = next(row for row in archive["studies"] if
                  (row["cohort"], row["result_rate"], row["dma"], row["lhs_slots"]) == ("primary", 256, 4, 2))

    def plans(rate):
        for case in cohort["cases"]:
            if case["mode"] == "result":
                continue
            handoff = case["handoff"]
            for row in case["rows"]:
                built = []

                def calendar(*args):
                    cal = RecordedGradient(*args)
                    built.append(cal)
                    return cal

                packed = case["mode"] == "packed"
                actual = make_calendar(source, prepared, row["traversal"], rate, packed, row["slots"],
                                       row["placement"], result_rate=256, calendar_type=calendar,
                                       lhs_slots=2, handoff=handoff)
                if rate == 4:
                    for key in ("finish", "first_full_row", "completions_sha256", "peak"):
                        assert actual[key] == row[key]
                assert actual["bytes"] == row["bytes"] and actual["peak"] == row["peak"]
                cal, = built
                ends = [i for i, t in enumerate(cal.tasks) if t[2] == "gradient_return"]
                for policy, trace in cal.traces.items():
                    cal.trace = trace
                    first = min(ends, key=trace[1].__getitem__)
                    plan = FrozenService(cal, {"final": ends, "first": [first]}, 0,
                                         {"retention_capture_read", "raw_spill_read", "encode_or_raw", "raw_spill"})
                    label = [case["mode"], handoff, row["traversal"], row["slots"], row["placement"], policy]
                    yield label, plan

    return plans


def sana_menu():
    retained, timed, source, native = (json.loads(p.read_bytes()) for p in (RETAINED, TIMED, INPUT, PARENT))
    profile = next(p for p in timed["results"] if p["ports"] == "wide")
    control = next(row for row in source["results"]["sana"]
                   if row["core_vectors"] == TILE and row["dma_profile"] == "rolling_lhs")
    shape = Shape(**control["shape"])
    parents = next(r for r in retained["profiles"] if r["ports"] == "wide")["candidates"]

    def plans(rate, bridge=None):
        revised = dict(profile, dma_B_per_tick=rate)
        tail = phased_tail(shape, native["geometry"], revised)
        for layout in parents:
            order, quota, kept = (layout[k] for k in ("order", "quota", "retained"))
            if bool(kept) != bool(bridge):
                continue
            plan = next(r for r in timed["plans"] if r["order"] == order)
            comparison = next(r for r in profile["comparison"] if r["order"] == order)

            def calendar(dma, result, rhs, slots):
                return SanaBridge(dma, result, rhs, slots, bridge or 256, shape, tail["panel_group"])

            cal, phase, suffix, actual_kept, base, argument = build_calendar(
                shape, plan, comparison, revised, tail, quota, bool(kept), calendar_type=calendar,
                qkv_route=MODES["one_tile_turn_reuse"], qkv_builder=coupled_schedule)
            cal.result_base = base
            cal.phase_task = phase
            cal.raw_exports = [i for i, (_, _, name, _) in enumerate(cal.tasks)
                               if name == ("row_ready" if order == "panel_backing" else "bridge_raw_store")]
            assert len(cal.raw_exports) == shape.rows
            assert actual_kept == kept and argument == layout["rhs_args"]
            assert base + kept * cal.row_bytes == layout["result_bytes"]
            ends = [i for i, task in enumerate(cal.tasks) if task[2] == "qkv_store"]
            endpoints = dict(final=ends, first=cal.qkv_tile_writes[0], skip=cal.raw_exports)
            for policy in PRIORITIES:
                cal.simulate(policy)
                label = ["result" if kept else "dma", order, quota, kept, policy]
                yield label, FrozenService(cal, endpoints, suffix, {"retained_norm_store", "bridge_norm_store"})

    return plans


def scenario(incumbent, allowance, share):
    period = incumbent.base["final"] // BURSTS
    duration = period * share // SHARE_DIVISOR
    assert duration + max(allowance.values()) < period
    for phase in range(PHASE_DIVISOR if share else 1):
        times = [phase * period // PHASE_DIVISOR + i * period for i in range(BURSTS)] if duration else []
        releases = {PORTS[0]: times, PORTS[1]: [t + duration for t in times]}
        yield releases, duration, calendars(releases, duration, allowance)


def port_map(plan):
    return [ports(plan, i) for i in range(len(plan.parents))]


def replay(plan, accesses, samples, policy, allowance):
    series = []
    for releases, duration, fixed in samples:
        if policy == "priority":
            result = priority_schedule(plan, accesses, releases, duration)
        else:
            result = reserved_schedule(plan, accesses, fixed[policy])
        metrics = audit(plan, accesses, result, releases, duration, allowance)["times"]
        series.append(metrics)
    return series


def compare(menu, samples, baseline, allowance):
    best = None
    checked = screened = 0
    ranking = lambda trial: (max(row["final"] for row in trial["series"]),
                             sum(row["final"] for row in trial["series"]))
    for label, plan in menu:
        if best and plan.base["final"] > ranking(best)[0]:
            screened += 1
            continue
        if any(plan.base[k] > min(row[k] for row in baseline) for k in plan.base if k != "final"):
            screened += 1
            continue
        accesses = port_map(plan)
        if any(v > allowance[k] for k, v in clearance(plan, accesses).items()):
            # Fixed grants remain feasible even if a long native operation
            # prevents guaranteeing immediate request priority.
            policies = list(samples[0][2])
        else:
            policies = ["priority", *samples[0][2]]
        if not samples[0][1]:
            policies = ["priority"]
        checked += 1
        for policy in policies:
            series = replay(plan, accesses, samples, policy, allowance)
            if any(row[k] > control[k] for row, control in zip(series, baseline, strict=True)
                   for k in row if k != "final"):
                continue
            trial = dict(label=label, grant=policy, series=series, base=plan.base)
            if best is None or ranking(trial) < ranking(best):
                best = trial
    return dict(best=best, checked=checked, screened=screened)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("gradient", "sana"), required=True)
    parser.add_argument("--share", type=int, choices=(0, 4), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    is_gradient = args.cohort == "gradient"
    reference = (gradient(16) if is_gradient else sana())[0]
    incumbent = reference["packed" if is_gradient else "dma"]
    clearances = [clearance(plan, port_map(plan)) for plan in reference.values()]
    allowance = {p: max(row[p] for row in clearances) for p in PORTS}
    samples = list(scenario(incumbent, allowance, args.share))
    baseline = replay(incumbent, port_map(incumbent), samples, "priority", allowance)
    if is_gradient:
        make = gradient_menu()
        bridge = compare([(["result", "archived-16"], reference["result"])], samples, baseline, allowance)
        rates = (4, 8, 12, 16, 20, 24)
    else:
        make = sana_menu()
        bridge = compare(make(256, bridge=16), samples, baseline, allowance)
        rates = (256, 272)
    backed = {str(rate): compare(make(rate), samples, baseline, allowance) for rate in rates}
    outcome = dict(cohort=args.cohort, share=args.share, background_duration=samples[0][1],
                   allowance=allowance, baseline=baseline, bridge=bridge, backing=backed)
    print(outcome, flush=True)
    args.output.write_text(json.dumps(outcome, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
