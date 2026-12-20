"""Price a common third client when comparing bridge and backing DMA service."""

import argparse
from itertools import product
import json
from pathlib import Path

from bridge_dma_tradeoff import gradient_menu, port_map
from dual_sram_grants import audit, calendars, priority_schedule, reserved_schedule
from result_port_arrival_phase import gradient
from result_port_burst_contract import BURSTS, PHASE_DIVISOR


DMA = "dma"
ALLOWANCE = {"result": 256, "argument": 128, DMA: 128}
WIDTHS = (4, 20)
ARCHIVE = Path(__file__).resolve().parents[1] / "reports/statistics/2026-12-20-bridge-dma-tradeoff/gradient-4.json"


def workload(period, packet_bytes, rate):
    duration = (packet_bytes + rate - 1) // rate
    allowances = dict(ALLOWANCE, dma=min(ALLOWANCE[DMA], period - duration))
    assert allowances[DMA] >= 0
    durations = {"result": 138, "argument": 138, DMA: duration}
    samples = []
    for phase, shift in product(range(PHASE_DIVISOR), (0, period // 2)):
        releases = [phase * period // PHASE_DIVISOR + i * period for i in range(BURSTS)]
        dma_releases = [t + shift for t in releases] if duration else []
        requests = {"result": releases, "argument": [t + 138 for t in releases]}
        fixed = calendars(requests, 138, allowances)
        for label in tuple(fixed):
            ends = {"early": 0, "middle": allowances[DMA] // 2, "late": allowances[DMA]}
            for position, offset in ends.items():
                intervals = [(r + offset, r + offset + duration) for r in dma_releases]
                if not duration and position != "early":
                    continue
                fixed[f"{label}/{position}"] = dict(fixed[label], dma=intervals)
            del fixed[label]
        requests[DMA] = dma_releases
        # The intersection of all legal grants is compulsory even
        # if the scheduler knows future arrivals and may move grants.
        forced = [(r + allowances[DMA], r + duration) for r in dma_releases
                  if duration > allowances[DMA]]
        samples.append((requests, fixed, forced))
    return samples, durations, allowances


def result(plan, accesses, samples, durations, allowances, *, policy):
    times = []
    for requests, grants, _ in samples:
        if policy == "priority":
            replay = priority_schedule(plan, accesses, requests, durations)
            if any(start > release + allowances[port]
                   for port in requests
                   for release, (start, _) in zip(requests[port], replay[2][port], strict=True)):
                return None
        else:
            replay = reserved_schedule(plan, accesses, grants[policy])
        times.append(audit(plan, accesses, replay, requests, durations, allowances)["times"])
    return times


def relaxed(plan, accesses, samples):
    return [plan.measure(reserved_schedule(plan, accesses, {DMA: forced})[1])
            for _, _, forced in samples]


def screen(plan, floor, baseline, upper):
    if any(row["first"] > bound["first"] for row, bound in zip(floor, baseline, strict=True)):
        return True
    return upper is not None and max(row["final"] for row in floor) > upper


def evaluate(menu, packet_bytes, period, rate, baseline):
    samples, durations, allowances = workload(period, packet_bytes, rate)
    best = None
    checked = screened = 0
    optimistic = None
    for label, plan in menu:
        accesses = port_map(plan)
        floor = relaxed(plan, accesses, samples)
        lower = max(row["final"] for row in floor)
        optimistic = min(optimistic, lower) if optimistic is not None else lower
        if screen(plan, floor, baseline, best["worst"] if best else None):
            screened += 1
            continue
        checked += 1
        policies = ("priority", *samples[0][1])
        if "dma" not in set().union(*accesses):
            policies = [p for p in policies if p == "priority" or p.endswith("/early")]
        for policy in policies:
            series = result(plan, accesses, samples, durations, allowances, policy=policy)
            if series is None or any(row["first"] > upper["first"]
                                     for row, upper in zip(series, baseline, strict=True)):
                continue
            worst = max(row["final"] for row in series)
            total = sum(row["final"] for row in series)
            if best is None or (worst, total) < (best["worst"], best["total"]):
                best = dict(label=label, grant=policy, series=series, worst=worst, total=total,
                            no_background=plan.base, optimistic=lower)
    return dict(rate=rate, duration=durations[DMA], start_allowance=allowances[DMA],
                best=best, screened=screened, checked=checked, lower=optimistic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bytes", type=int, choices=(0, 1024, 2048, 3072, 4096), required=True)
    parser.add_argument("--bridge-first-deadline", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plans, _ = gradient(16)
    incumbent = plans["packed"]
    period = incumbent.base["final"] // BURSTS
    samples, durations, allowances = workload(period, args.bytes, WIDTHS[0])
    baseline = result(incumbent, port_map(incumbent), samples, durations, allowances, policy="priority")
    archive = json.loads(ARCHIVE.read_bytes())
    assert baseline == [row for row in archive["baseline"] for _ in ("aligned", "offset")]
    assert not any(DMA in used for used in port_map(plans["result"]))
    bridge = evaluate([(["result", "archived-16"], plans["result"])],
                      args.bytes, period, WIDTHS[0], baseline)
    first_deadline = None
    if args.bridge_first_deadline:
        first_deadline = max(row["first"] for row in bridge["best"]["series"])
        baseline = [dict(row, first=min(row["first"], first_deadline)) for row in baseline]
    make = gradient_menu()
    backing = evaluate(make(WIDTHS[1]), args.bytes, period, WIDTHS[1], baseline)
    assert bridge["best"]["worst"] == 8683
    if not args.bytes and first_deadline is None:
        assert backing["best"]["worst"] == 7473
    output = dict(packet_bytes=args.bytes, bursts=BURSTS, period=period, first_deadline=first_deadline,
                  baseline=baseline, bridge=bridge, backing=backing)
    print(args.bytes, {"bridge": bridge["best"]["worst"], "backing": backing["best"]}, flush=True)
    args.output.write_text(json.dumps(output, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
