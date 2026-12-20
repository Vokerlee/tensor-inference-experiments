"""Test a static result-SRAM placement certificate from archived graph calendars."""

import argparse
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path

from residual_k_service_calendar import PRIORITIES, Shape
from residual_layer_placement import ceil_div
from sana_native_receiver import phased_tail
from sana_retained_qkv import PARENT, build_calendar
from sana_ordered_consumer import CAPACITY, ConsumerCalendar, INPUT, REPORTS, TIMED


GRADIENT = REPORTS / "2026-12-20-gradient-result-port" / "result.json"
SANA = REPORTS / "2026-12-20-sana-retained-qkv" / "result.json"
BRIDGE_RATES = (256, 64, 16)
MOVES = {"retained_norm_store", "retained_norm_load"}


def classify(intervals):
    """Certify a strict winner across route families or return no decision."""
    for route, (_, upper) in intervals.items():
        if all(upper < low for other, (low, _) in intervals.items() if other != route):
            return route
    return None


def calibrate(archive):
    checks = []
    for cohort in ("primary", "independent"):
        for profile in archive[cohort]:
            by_route = {"packed": [], "dma_raw": [], "result_raw": []}
            for row in profile["candidates"]:
                route = "packed" if row["packed"] else row["spill_port"] + "_raw"
                by_route[route].append(row)
            intervals = {}
            for route, rows in by_route.items():
                intervals[route] = [min(max(r["service_by_resource"].values()) for r in rows),
                                    min(r["finish"] for r in rows)]
            actual = min(intervals, key=lambda route: intervals[route][1])
            predicted = classify(intervals)
            assert predicted in (None, actual)
            checks.append(dict(cohort=cohort, rate=profile["result_rate"],
                               interval=intervals, predicted=predicted, scheduled=actual))
    return checks


class PricedResult(ConsumerCalendar):
    """Serialize a cut-through move plus its endpoint on the result service."""

    def __init__(self, dma, result, rhs, quota, bridge_rate):
        super().__init__(dma, result, rhs, quota)
        self.bridge_rate = bridge_rate
        self.extra_ticks = Counter()
        self.common_result = Counter()

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        if resource == "result":
            normal = ticks if ticks is not None else ceil_div(amount, self.rates["result"])
            if kind in MOVES:
                assert ticks is None
                extra = ceil_div(amount, self.bridge_rate)
                self.extra_ticks[kind] += extra
                ticks = normal + extra
            else:
                self.common_result[kind] += normal
        return super().add(resource, amount, kind, *dependencies, ticks=ticks)


def mandatory_window(jobs):
    """Bound completion by work bracketed by a release and a downstream tail."""
    releases = sorted({release for release, _, _ in jobs})
    if not releases:
        return 0
    anchors = {releases[(len(releases) - 1) * p // 16] for p in range(17)}
    ordered = sorted(jobs, key=lambda job: job[1], reverse=True)
    best = 0
    for anchor in anchors:
        work = 0
        for release, tail, ticks in ordered:
            if release >= anchor:
                work += ticks
                best = max(best, anchor + work + tail)
    return best


def floors(tasks, phase):
    end = []
    tail = [0] * len(tasks)
    services = [Counter(), Counter()]
    path = [0, 0]
    for i, (resource, ticks, _, deps) in enumerate(tasks):
        assert all(j < i for j in deps)
        group = int(i > phase)
        services[group][resource] += ticks
        length = ticks + max((end[j] for j in deps if (j > phase) == bool(group)), default=0)
        end.append(length)
        path[group] = max(path[group], length)
    jobs = [{}, {}]
    for i in reversed(range(len(tasks))):
        resource, ticks, _, deps = tasks[i]
        group = int(i > phase)
        for dep in deps:
            if (dep > phase) == bool(group):
                tail[dep] = max(tail[dep], tail[i] + ticks)
        if ticks:
            jobs[group].setdefault(resource, []).append((end[i] - ticks, tail[i], ticks))
    whole = services[0] + services[1]
    phase_lower = [max(max(work.values()), critical) for work, critical in zip(services, path)]
    windows = [{key: mandatory_window(rows) for key, rows in work.items()} for work in jobs]
    window_lower = sum(max(lower, *work.values()) for lower, work in zip(phase_lower, windows))
    return max(max(whole.values()), *path), sum(phase_lower), window_lower, windows


def sana_cases(shape, plan_by_order, original, timed, priced):
    for profile in timed["results"]:
        old = next(row for row in original["profiles"] if row["ports"] == profile["ports"])
        comparisons = {row["order"]: row for row in profile["comparison"]}
        tail = phased_tail(shape, priced["geometry"], profile)
        for rate in BRIDGE_RATES:
            pending = []
            for case in old["candidates"]:
                order, quota, keep = case["order"], case["quota"], bool(case["retained"])

                def make(dma, result, rhs, size):
                    return PricedResult(dma, result, rhs, size, rate)

                args = (shape, plan_by_order[order], comparisons[order], profile, tail, quota, keep)
                cal, phase, suffix, retained, reserved, argument = build_calendar(*args, calendar_type=make)
                assert retained == case["retained"]
                assert argument == case["rhs_args"] and reserved <= case["result_bytes"] <= CAPACITY
                assert sum(cal.bytes[kind] for kind in MOVES) == case["local_bytes"]
                low, phase_low, window_low, windows = floors(cal.tasks, phase)
                upper = case["ticks"] + sum(cal.extra_ticks.values())
                row = dict(order=order, quota=quota, route="result" if keep else "dma",
                           old=case["ticks"], bytes=case["result_bytes"],
                           global_lower=low + suffix, phase_lower=phase_low + suffix,
                           window_lower=window_low + suffix, serial_upper=upper,
                           added_ticks=dict(cal.extra_ticks),
                           common_result=dict(cal.common_result), window_by_resource=windows)
                assert row["global_lower"] <= row["phase_lower"] <= row["window_lower"] <= upper
                pending.append((row, args, suffix))
            route_intervals = {}
            phase_intervals = {}
            for route in ("dma", "result"):
                rows = [row for row, _, _ in pending if row["route"] == route]
                upper = min(r["serial_upper"] for r in rows)
                route_intervals[route] = [min(r["window_lower"] for r in rows), upper]
                phase_intervals[route] = [min(r["phase_lower"] for r in rows), upper]
            predicted = classify(route_intervals)
            result = []
            for row, args, suffix in pending:
                cal, *_ = build_calendar(*args, calendar_type=make)
                calendar = min((cal.simulate(p) for p in PRIORITIES), key=lambda r: (r["finish"], r["policy"]))
                scheduled = calendar["finish"] + suffix
                # The stretched archived order also remains a feasible static witness.
                row.update(heuristic=scheduled, witness=min(scheduled, row["serial_upper"]),
                           policy=calendar["policy"], digest=calendar["completions_sha256"])
                assert row["window_lower"] <= row["witness"]
                if row["route"] == "dma":
                    assert scheduled == row["old"]
                result.append(row)
            by_route = {route: min(r["witness"] for r in result if r["route"] == route)
                        for route in route_intervals}
            winner = min(by_route, key=by_route.__getitem__)
            assert predicted in (None, winner)
            yield dict(profile=profile["ports"], bridge_rate=rate, intervals=route_intervals, phase_intervals=phase_intervals,
                       predicted=predicted, best_witness=by_route, candidates=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = (GRADIENT, SANA, TIMED, INPUT, PARENT)
    manifests = {p.parent.name: sha256(p.read_bytes()).hexdigest() for p in inputs}
    gradient, sana, timed, source, priced = (json.loads(p.read_bytes()) for p in inputs)
    control = next(row for row in source["results"]["sana"]
                   if row["core_vectors"] == 128 and row["dma_profile"] == "rolling_lhs")
    shape = Shape(**control["shape"])
    assert priced["calendar_sha256"] == manifests[TIMED.parent.name]
    assert sana["parent_sha256"] == manifests[PARENT.parent.name]
    assert timed["parent_sha256"] == manifests[INPUT.parent.name]
    plans = {plan["order"]: plan for plan in timed["plans"]}
    records = list(sana_cases(shape, plans, sana, timed, priced))
    result = dict(status="complete", inputs=manifests, calibration=calibrate(gradient), transfer=records)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for record in records:
        print(record["profile"], record["bridge_rate"], record["predicted"], record["best_witness"], flush=True)


if __name__ == "__main__":
    main()
